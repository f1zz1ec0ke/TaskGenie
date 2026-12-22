from __future__ import annotations

import asyncio
import contextlib
import itertools
import json
import logging
import os
import posixpath
import re
import time
import uuid
from collections.abc import Awaitable, Callable, Iterable
from pathlib import Path
from typing import Any, Literal

from taskgenie.archivist import (
    CompactionSkipped,
    CompactionTransientFailure,
    compact_messages,
    is_instruction,
    latest_instruction,
)
from taskgenie.config import CONFIG
from taskgenie.context import (
    count_tokens,
    dump_large_tool_result,
    dumped_part_bytes,
    should_compact,
    tool_output_limit_bytes,
    tool_result_room,
    whole_text,
    whole_values,
)
from taskgenie.deliverables import Deliverables, Item
from taskgenie.events import BUS, Event
from taskgenie.images import ImageReply
from taskgenie.live import LIVE
from taskgenie.llm import LLM, WaitCallback
from taskgenie.llm import is_context_length_error as _is_context_length_error
from taskgenie.org import Org, current_org
from taskgenie.prompts import (
    CUT_OFF_NUDGE,
    DATE_NOTE_PREFIX,
    NEVER_ANSWERED_NOTE,
    NO_TOOL_CALL_NUDGE,
    SILENT_PREFIX,
    UNFINISHED_PREFIX,
    manager_prompt,
    today,
    tools_note,
    worker_prompt,
)
from taskgenie.result import RunResult
from taskgenie.scheduler import lane_for_role
from taskgenie.tools import REGISTRY, jobs
from taskgenie.tools.work import (
    _UNLISTED_DIRS,
    release_files,
    scratch_for,
    walk_files,
)

logger = logging.getLogger(__name__)

RoleType = Literal["ceo", "manager", "worker"]
# "interrupted": the agent's run was cancelled from outside (Ctrl+C, its
# parent finished without awaiting it) rather than failing. Its history is
# sealed and intact, so a parent can `assign` it again to continue.
Status = Literal[
    "idle", "working", "done", "blocked", "fired", "exhausted", "error", "interrupted"
]
# The ones that mean its task ended before it was finished, and how.
_TASK_OPEN = {
    "interrupted": "it was cut off: your run was stopped",
    "error": "it was cut off: an error ended your run",
    "exhausted": "it was cut off: you ran out of turns",
    "blocked": "you're blocked",
}


def _interrupted_tool_note(tool_name: str) -> str:
    """Tool reply recorded when a run is cancelled mid-tool-call."""
    note = (
        f"[interrupted: the run was stopped while `{tool_name}` was in "
        "progress; its effects may be partial."
    )
    if tool_name == "await_results":
        note += (
            " Task handles issued before the interruption are no longer "
            "live; check your subordinates and `assign` them again to continue."
        )
    return note + "]"


def seal_unanswered_tool_calls(messages: list[dict[str, Any]]) -> int:
    """Give every tool call in `messages` that has no `tool` reply one, in
    place, right after its batch's replies. Returns how many were added.

    A history saved while a turn was in flight can end with an assistant
    message whose calls never got answered; sent as-is, the API 400s.
    """
    added = 0
    i = 0
    while i < len(messages):
        msg = messages[i]
        calls = msg.get("tool_calls") if msg.get("role") == "assistant" else None
        i += 1
        if not calls:
            continue
        answered = set()
        while i < len(messages) and messages[i].get("role") == "tool":
            answered.add(messages[i].get("tool_call_id"))
            i += 1
        for call in calls:
            call_id = call.get("id")
            if call_id in answered:
                continue
            name = (
                (call.get("function") or {}).get("name") or call.get("name") or "tool"
            )
            messages.insert(
                i,
                {
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": _interrupted_tool_note(name),
                },
            )
            i += 1
            added += 1
    return added


# Tools that write a file: (where, the argument naming it). A result
# starting "ERROR" or "[" is a failure (see tools/work.py).
_WRITE_TOOLS = {
    "write_workspace": ("workspace", "path"),
    "edit_workspace": ("workspace", "path"),
    "copy_to_workspace": ("workspace", "workspace_path"),
    "restore_workspace": ("workspace", "path"),
    "write_file": ("scratch", "path"),
}


def _slug(name: str) -> str:
    """A filesystem- and URL-safe form of an agent name, for its id."""
    slug = re.sub(r"[^A-Za-z0-9_]+", "-", name).strip("-")[:40].strip("-")
    return slug or "agent"


def _norm_rel(path: str, root: str | None = None) -> str:
    """`path` relative to `root`, however an agent wrote it (`./a`, `/a`, or
    absolute: `<root>/a`)."""
    path = posixpath.normpath(path.replace("\\", "/"))
    if root:
        path = path.removeprefix(f"{Path(root).as_posix()}/")
    return path.lstrip("/")


def _not_json(constant: str) -> Any:
    raise ValueError(f"{constant} isn't JSON (leave it out, or send a number)")


def _load_arguments(raw: Any) -> dict[str, Any]:
    """A tool call's arguments: a JSON object, or ValueError / TypeError.
    Strictly JSON: Python's NaN and Infinity went on to the browser, which
    couldn't read the message they were in."""
    if not raw:
        return {}
    raw = whole_text(raw)
    args = json.loads(raw, parse_constant=_not_json)
    if not isinstance(args, dict):
        raise TypeError(f"arguments must be a JSON object, not {type(args).__name__}")
    # (Escaped, half a character is still only text: \\ud83d.)
    return whole_values(args) if "\\ud" in raw.lower() else args


def _cut_off_call(name: str) -> str:
    """What an agent hears of a call the output limit cut short. (Told only
    that its JSON was broken, it had no reason not to send the same huge one
    again.)"""
    limit = CONFIG.max_output_tokens
    return (
        f"[tool_args_error] Your {name} call was cut off at the output limit"
        + (f" ({limit:,} tokens a reply, thinking included)" if limit else "")
        + ", so nothing was done. The same call would be cut off again. "
        + (
            "Write the file's first part, then add each next one with mode 'append'."
            if name == "write_workspace"
            else "Make it shorter, or do it in several calls."
        )
    )


def _object_arguments(raw: Any) -> str:
    """A tool call's arguments as stored: the model's own string when it's
    a JSON object (so the request matches what the server generated), else
    "{}"."""
    if isinstance(raw, str) and raw.strip():
        try:
            args = _load_arguments(raw)
        except (TypeError, ValueError):
            return "{}"
        raw = whole_text(raw)
        if "\\ud" in raw.lower() and args != json.loads(raw):
            return json.dumps(args, ensure_ascii=False)
        return raw
    return "{}"


# The most a `message` may carry: it lands in the recipient's recent
# messages, which a compaction keeps verbatim.
MAX_MESSAGE_CHARS = 20_000

# Tools that only wait on others: a turn of just these doesn't use up the
# turn limit (see _run_loop).
_WAIT_TOOLS = frozenset({"await_results", "wait_for_messages"})

# Tools that only talk, wait or look who's doing what: any other is work
# (Agent._acts). And how many messages in a row one agent may send another
# with no work by either in between: two that answer everything never ended
# their tasks (each answer is mail to read first).
_TALK_TOOLS = _WAIT_TOOLS | {"message", "check_status", "directory", "reply_to_user"}
_MAX_TALK = 20

# How many times in a row an agent whose team is still at work, and that says
# nothing, is told so before its task ends in an error (and the team's with it).
_MAX_SILENT = 5

# Orders mail exactly (time.time() ticks every ~15 ms on Windows): what was
# sent after a given moment is what has a higher number than mail_mark().
_MAIL_SEQ = itertools.count(1)


def mail_mark() -> int:
    """A number every message sent from now on will be above."""
    return next(_MAIL_SEQ)


async def cancel_and_wait(tasks: list[asyncio.Task[Any]], seconds: float) -> bool:
    """Cancel `tasks` and wait until they've ended, `seconds` at most: one
    stuck where it can't be interrupted mustn't hold up the rest. Whether all
    did. (`wait_for` around a `gather` is no limit: it waits for what it
    cancels, however long that takes.)"""
    for t in tasks:
        t.cancel()
    done, stuck = await asyncio.wait(tasks, timeout=seconds)
    for t in done:
        if not t.cancelled():
            t.exception()  # (looked at, or asyncio logs it as never retrieved)
    return not stuck


# How long an agent awaited by its manager must have been waiting for a
# message before await_results tells the manager (a worker polling with
# short waits isn't holding for anything).
_HOLD_SECONDS = 10.0
# How many runs in a row mail may start, each by a message from the one before
# (`Agent._wakes`): a question passed on to a lead who asks another gets there;
# two agents thanking each other stop. Down one's own team doesn't count: that
# ends by itself.
_MAX_MAIL_HOPS = 3

# A `complete` report that's a stand-in, not a report (see
# Agent._placeholder_refusal): "placeholder", "placeholder2", "TODO", "...".
_PLACEHOLDER_REPORT = re.compile(
    r"[\s\W_]*(placeholder|todo|tbd|tba|wip|x{3,}|\.{3,}|\u2026|<[^<>]*>)[\s\W_]*\d*[\s\W_]*",
    re.IGNORECASE,
)


# A path a report claims: with a folder in it (`src/game.js`), not a URL,
# a version ("v1.0.8") or a library ("Three.js"); an extension has a letter
# in it, so units aren't paths ("2.0 s/1.5 s", "240 s/22.5-min").
_CLAIMED_PATH = re.compile(
    r"(?<![\w/:.@-])((?:[\w.-]+/)+[\w.-]*\.(?=[0-9]*[A-Za-z])[A-Za-z0-9]{1,8})"
    r"(?![\w/-])"
)


# Extensions a claimed file may have. Anything else after a dot isn't taken
# for a file: "compaction/compaction.count", "payload/result.status".
_FILE_EXTS = frozenset(
    """
    js mjs cjs ts tsx jsx json jsonl md txt html htm css scss py pyi sh bash
    ps1 bat cmd toml yaml yml ini cfg conf xml csv tsv log sql env lock
    png jpg jpeg gif webp svg ico bmp tif tiff avif
    wav mp3 ogg oga flac m4a aac opus mid midi mp4 webm mov avi mkv
    glb gltf obj fbx stl dae mtl bin hdr exr ktx ktx2 dds
    ttf otf woff woff2 pdf zip gz tgz tar 7z wasm map
    c h cc cpp hpp rs go java kt swift rb php lua cs vue svelte
    glsl vert frag wgsl hlsl ipynb diff patch
    """.split()  # noqa: SIM905 -- a hundred quoted words don't read better
)

# Words around a path in a report naming it as missing on purpose: an error
# quoted ("does not exist: x/y.txt"), a probe ("nonexistent x/y.txt").
_NAMED_AS_MISSING = re.compile(
    r"\b(?:not? (?:such|exist)|does(?:n't| not) exist|non-?existent|not found|"
    r"missing|removed|deleted|planned|would be|will be|todo)\b",
    re.IGNORECASE,
)


# Where `_save_reports` keeps a report a lead got: its own scratch.
_SAVED_REPORT = re.compile(r"reports/task-[0-9a-f]+-[^/]+\.md$")


def _claims_a_path(text: str) -> bool:
    """Whether a `_CLAIMED_PATH` match reads as one path. A live run's
    refusals were all slashes meaning "or" -- "audio.js/AudioBus.js",
    "v1.0.16/v1.0.17", "1.0/0.94/0.88", "RESULTS.json/.md" -- or an import
    ("./track/TrackAPI.js", relative to the file importing it): a folder
    with a dot in its name (other than a leading one, `.github`) is taken
    for one of those. A path shortened ("workspace/.../x.txt") or with an
    extension files don't have isn't a claim either."""
    if "://" in text or text.startswith(("/", "./", "../")):
        return False
    if "..." in text or "\u2026" in text:
        return False
    if text.rsplit(".", 1)[-1].lower() not in _FILE_EXTS:
        return False
    folders = text.split("/")[:-1]
    return all("." not in f.lstrip(".") for f in folders if f)


def _claimed_paths(report: str) -> list[str]:
    """The workspace files a report claims (`_claims_a_path`), but not one
    named as missing around it ("read x/y.txt:" and the error quoted on the
    next line, "ERROR: file does not exist"), nor a report TaskGenie saved
    in a lead's scratch (`reports/task-...`, quoted by its reviewers)."""
    found = set()
    for m in _CLAIMED_PATH.finditer(report):
        path = m.group(1).rstrip(".,:;)")
        if not _claims_a_path(path) or _SAVED_REPORT.match(path):
            continue
        around = (
            report[max(0, m.start() - 160) : m.start()]
            + " "
            + report[m.end() : m.end() + 160]
        )
        if not _NAMED_AS_MISSING.search(around):
            found.add(path)
    return sorted(found)


# Folders a path from a report may be relative to (a project in a folder:
# "src/game.js" for "game/src/game.js"), not searched.
_SKIP_FOLDERS = frozenset({"node_modules", ".git", "__pycache__", ".venv", "venv"})


def _in_workspace(base: Path, rel: str, scratch: Path | None = None) -> bool:
    """Whether `rel` is a file in the workspace at `base`, or in a folder of
    it up to three deep, or in the agent's `scratch` (in a thread); or its
    name is a file in one of those folders ("CrowdArea/CrowdAreas.js" for
    src/audio/CrowdAreas.js: a class and its file). Paths as
    the tools write them count: "workspace/x.txt", and a saved report
    "reports/task-....md" is in scratch; "scratch/x.png" is some agent's
    scratch (not the workspace: not this check's business)."""
    try:
        rel = posixpath.normpath(rel)
        if rel.startswith("scratch/"):
            return True
        if scratch is not None and os.path.lexists(scratch / rel):
            return True
        rel = rel.removeprefix("workspace/")
        if os.path.lexists(base / rel):
            return True
        name = posixpath.basename(rel)
        if os.path.lexists(base / name):
            return True
        roots = [str(base)]
        for _ in range(3):
            subs = []
            for root in roots:
                try:
                    with os.scandir(root) as it:
                        for e in it:
                            if e.name not in _SKIP_FOLDERS and e.is_dir(
                                follow_symlinks=False
                            ):
                                if os.path.lexists(
                                    os.path.join(e.path, rel)
                                ) or os.path.lexists(os.path.join(e.path, name)):
                                    return True
                                subs.append(e.path)
                except OSError:
                    pass
            roots = subs[:300]
        return False
    except (OSError, ValueError):
        return True


def _charter_line(agent: Agent, limit: int = 120) -> str:
    """The first line of an agent's charter (what it owns)."""
    prompt = agent.system_prompt or ""
    start = prompt.find("Charter:\n---\n")
    text = prompt[start + 13 :] if start >= 0 else ""
    line = next((s.strip() for s in text.splitlines() if s.strip()), "")
    if not line:
        return agent.role_type
    return line if len(line) <= limit else line[: limit - 1].rstrip() + "…"


# Arguments sent under another tool's name for the same thing: taken as
# meant (unambiguous: the tool has no such argument).
_ARG_ALIASES: dict[str, dict[str, str]] = {
    "message": {"task": "text", "message": "text", "content": "text"},
}


def _fit_args(name: str, args: dict[str, Any]) -> tuple[dict[str, Any], str | None]:
    """Fit a call's arguments to the tool's schema where that's
    unambiguous -- an object where a string belongs becomes its JSON (a task
    sent as a dict would otherwise sit in a message's `content` and fail
    every later request), a lone string where a list belongs becomes a
    one-item list, "3" or 3.0 where an integer belongs becomes 3, and an
    optional argument sent as null is left out. Returns the arguments, or
    what's wrong with them."""
    schema = REGISTRY.get(name)
    if schema is None:
        return args, None
    params = (schema.get("function") or {}).get("parameters") or {}
    props = params.get("properties") or {}
    for wrong, right in _ARG_ALIASES.get(name, {}).items():
        # (A message sent with `task` -- assign's word -- failed outright.)
        if args.get(right) is None and args.get(wrong) is not None:
            args = {**{k: v for k, v in args.items() if k != wrong}, right: args[wrong]}
    missing = [k for k in params.get("required") or [] if args.get(k) is None]
    if missing:

        def choices(key: str) -> str:
            options = (props.get(key) or {}).get("enum")
            return f" ({' or '.join(map(str, options))})" if options else ""

        needed = ", ".join(f"`{k}`{choices(k)}" for k in missing)
        if not args:
            # Seen when a very long call (a whole file in one argument) doesn't
            # survive the server's tool-call parsing: it arrives empty.
            return args, (
                f"the call arrived with no arguments, but it needs {needed}. If "
                "it carried a long text (a whole file), it didn't come through: "
                "send it in smaller parts (several files, or write the first part "
                "and append the rest)"
            )
        # What did arrive: the model sees its own slip (`file` for `path`).
        got = ", ".join(f"`{k}`" for k in sorted(args))
        return args, f"missing {needed} (it arrived with {got})"
    out = dict(args)
    for key, spec in props.items():
        if key not in out or not isinstance(spec, dict):
            continue
        value, want = out[key], spec.get("type")
        if value is None and isinstance(want, str) and want != "null":
            # Optional (the required ones are checked above): null says "not
            # given", as many models write it.
            del out[key]
        elif want == "string" and not isinstance(value, str):
            out[key] = _as_text(value)
        elif want == "array":
            of = (spec.get("items") or {}).get("type")
            if isinstance(value, str) and value.lstrip()[:1] in ("[", "{"):
                # (The list, or its one object, written as JSON text.)
                with contextlib.suppress(ValueError):
                    value = json.loads(value)
            if isinstance(value, str) or (of == "object" and isinstance(value, dict)):
                value = [value]
            if not isinstance(value, list):
                return args, f"`{key}` must be a list"
            if of == "string":
                value = [_as_text(v) for v in value]
            elif of == "object" and not all(isinstance(v, dict) for v in value):
                return args, f"`{key}` must be a list of objects"
            out[key] = value
        elif want == "integer" and (
            isinstance(value, bool) or not isinstance(value, int)
        ):
            text = str(value).strip()
            try:
                # (30.0 is 30 -- some models write every number that way.)
                whole = float(text).is_integer()
                out[key] = int(float(text)) if "." in text else int(text)
            except ValueError:
                whole = False
            if not whole:
                return args, f"`{key}` must be an integer"
        elif want == "boolean" and not isinstance(value, bool):
            text = str(value).strip().lower()
            if text not in ("true", "false"):
                return args, f"`{key}` must be true or false"
            out[key] = text == "true"
        elif want == "object" and not isinstance(value, dict):
            return args, f"`{key}` must be an object"
    return out, None


# A reply cut off at the output limit with a history over this share of the
# context window: the history is compacted before the agent tries again. In
# a live run cut-offs grew with the history (0.14% of calls under 25K
# tokens, 0.5% at 150-200K, 6% past 200K), and a worker cut off at 90K,
# 101K and 104K tokens was fired -- a fresh start is its best chance.
_CUT_OFF_COMPACT_AT_PCT = 0.25

# A reply's reasoning cut off at the output limit keeps this much of its
# start and end in the history.
_RUNAWAY_HEAD_CHARS = 6000
_RUNAWAY_TAIL_CHARS = 3000


def _clip_runaway(reasoning: str) -> str:
    """The start and end of reasoning that ran to the output limit."""
    keep = _RUNAWAY_HEAD_CHARS + _RUNAWAY_TAIL_CHARS
    if len(reasoning) <= keep + 200:
        return reasoning
    dropped = len(reasoning) - keep
    return (
        reasoning[:_RUNAWAY_HEAD_CHARS]
        + f"\n\n[... {dropped:,} characters of this reasoning dropped: it ran to "
        "the output limit without deciding anything ...]\n\n"
        + reasoning[-_RUNAWAY_TAIL_CHARS:]
    )


def _as_text(value: Any) -> str:
    """A tool argument the model should have sent as a string. Models
    sometimes send an object or a list (a report as JSON); keep it, as text,
    rather than crash on it later (rendering, artifacts, the terminal)."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, ensure_ascii=False, indent=2, default=str)
    except (TypeError, ValueError):
        return str(value)


# check_status replies past this many characters show fewer levels.
_STATUS_MAX_CHARS = 24_000


def _short_args(args: dict[str, Any]) -> str:
    parts = []
    for k, v in (args or {}).items():
        sv = str(v)
        parts.append(f"{k}={sv if len(sv) <= 40 else sv[:37] + '...'}")
    return ", ".join(parts)


def _clip(text: str, n: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[: n - 1] + "..."


def _ago(seconds: float) -> str:
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"


def _subtree(agent: Agent) -> list[Agent]:
    out = [agent]
    for child in agent.children:
        out.extend(_subtree(child))
    return out


class Agent:
    """Recursive agent: CEO, manager, and worker are all this class with different prompts/tools."""

    def __init__(
        self,
        name: str,
        role_type: RoleType,
        system_prompt: str,
        parent: Agent | None = None,
        depth: int = 0,
        agent_id: str | None = None,
        org: Org | None = None,
    ) -> None:
        # The session this agent works for: its agents (by id) and its
        # scratch / workspace roots. A hire joins its parent's org.
        if org is None:
            org = parent.org if parent is not None else current_org()
        self.org: Org = org
        # The id names the agent's scratch dir and files: built from a safe
        # slug of the name the model chose, never the raw name.
        self.id = agent_id or f"{_slug(name)}-{uuid.uuid4().hex[:6]}"
        # Never another agent's id (same name, same random suffix: rare, but
        # it would silently replace that agent in the org).
        while agent_id is None and self.id in org.agents:
            self.id = f"{_slug(name)}-{uuid.uuid4().hex[:8]}"
        self.name = name
        self.role_type: RoleType = role_type
        self.system_prompt = system_prompt
        self.parent = parent
        self.depth = depth
        self.children: list[Agent] = []
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt}
        ]
        self.status: Status = "idle"
        self.task_assignments: dict[str, asyncio.Task[RunResult]] = {}
        self.task_targets: dict[str, str] = {}
        self.blocker_reason: str = ""
        self.blocker_needs: str = ""
        self.follow_ups: list[dict[str, Any]] = []
        # path -> "workspace" / "scratch": files this agent wrote, for the
        # fact sheet a compaction adds (the history it came from is gone).
        self.files_touched: dict[str, str] = {}
        # A lead's list of what it has to deliver, and the item of its own
        # lead's list it works on ([agent id, item id]): what it lists
        # meanwhile is part of that.
        self.deliverables = Deliverables()
        self._works_on: list[str] | None = None
        # Its last run was to answer a message, and ended before it had
        # (see NEVER_ANSWERED_NOTE).
        self._unanswered = False
        # Message-count high-water mark from the last (successful or
        # no-op) compaction attempt. _maybe_compact uses it to avoid
        # re-triggering every turn when one compact didn't bring the
        # history below threshold.
        self._compaction_floor: int = 0
        # Running tally of compaction activity for THIS agent. Surfaced
        # in RunResult.compaction_stats so the parent (via
        # await_results) can see whether their child had to compact and
        # how aggressively -- useful signal for "this task was too big
        # for one agent, split it next time". Updated in
        # _maybe_compact's finally block.
        self.compaction_stats: dict[str, int | float] = {
            "count": 0,  # successful compactions
            "skipped": 0,  # CompactionSkipped + "no shrink"
            "failed": 0,  # CompactionTransientFailure + unexpected
            "messages_compacted": 0,  # cumulative (before - after) on success
            "tokens_saved": 0,  # cumulative token reduction on success
            "duration_ms": 0.0,  # cumulative archivist LLM time
        }
        self.prompt_tokens: int = 0
        self.completion_tokens: int = 0
        # Of prompt_tokens, what the server read from its cache (if it says).
        self.cached_tokens: int = 0
        # (len(messages) sent, provider-reported prompt_tokens) from the
        # last successful LLM call. Lets _maybe_compact use the real token
        # count instead of only the chars/3 heuristic. Reset whenever
        # `messages` is replaced rather than appended to.
        self._usage_anchor: tuple[int, int] | None = None
        # How many entries of `follow_ups` have already ridden along on a
        # RunResult. Each result carries only the new ones, so a child
        # re-assigned several times doesn't re-deliver old suggestions.
        self._follow_ups_delivered: int = 0
        # What became of each task it gave out (`task_targets`), across
        # restarts: running (`task_assignments`), finished and unread
        # (`_undelivered_results`, saved), read (here, saved: handle ->
        # {"status": ..., "report": its file in scratch}), or none of these:
        # it stopped with the process it ran in.
        self._read_results: dict[str, dict[str, str]] = {}
        # The unread ones of an earlier process.
        self._restored_results: dict[str, dict[str, Any]] = {}
        # Messages from the user (web UI) waiting to be delivered: appended
        # to `messages` at the start of this agent's next turn.
        self.inbox: list[dict[str, Any]] = []
        # Set by the web UI; the run loop holds at its next turn boundary.
        self.paused: bool = False
        self._resume_event: asyncio.Event | None = None
        # Bumped by every event this agent emits (see save_fingerprint).
        self._revision: int = 0
        self.changed_on_load = False  # (set by from_dict)
        self._init_runtime()
        self.scratch_dir = scratch_for(self.id, root=org.scratch_root)
        # Shared workspace for deliverables: workers write here via
        # write_workspace; everyone can read it.
        self.workspace_dir = org.workspace_root
        org.agents[self.id] = self
        self._publish(
            "spawn",
            role_type=role_type,
            parent_id=parent.id if parent else None,
            parent_name=parent.name if parent else None,
            depth=depth,
            system_prompt=system_prompt,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "role_type": self.role_type,
            "system_prompt": self.system_prompt,
            "parent_id": self.parent.id if self.parent else None,
            "child_ids": [c.id for c in self.children],
            "depth": self.depth,
            # In a reply run: the status it goes back to after it (killed
            # mid-reply, a finished manager came back "interrupted", and
            # its finished work was assigned again).
            "status": (
                self.status
                if self.status == "fired"
                else self._status_before_reply or self.status
            ),
            "messages": self.messages,
            "scratch_dir": self.scratch_dir,
            "blocker_reason": self.blocker_reason,
            "blocker_needs": self.blocker_needs,
            "follow_ups": self.follow_ups,
            "follow_ups_delivered": self._follow_ups_delivered,
            "compaction_floor": self._compaction_floor,
            "told_date": self._told_date,
            "told_tools": self._told_tools,
            "compaction_stats": dict(self.compaction_stats),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cached_tokens": self.cached_tokens,
            "task_targets": dict(self.task_targets),
            "pending_results": self._undelivered_results(),
            "read_results": dict(self._read_results),
            "inbox": list(self.inbox),
            "files_touched": dict(self.files_touched),
            "deliverables": self.deliverables.to_dict() if self.deliverables else None,
            "works_on": self._works_on,
            "unanswered": self._unanswered,
        }

    def _count_usage(self, usage: dict[str, Any]) -> None:
        prompt = int(usage.get("prompt_tokens", 0) or 0)
        self.prompt_tokens += prompt
        self.completion_tokens += int(usage.get("completion_tokens", 0) or 0)
        self.cached_tokens += min(prompt, int(usage.get("cached_tokens", 0) or 0))

    def spent_tokens(self) -> int:
        """Tokens this agent cost: prompt tokens not read from the server's
        cache, plus completions."""
        return self.prompt_tokens - self.cached_tokens + self.completion_tokens

    def _undelivered_results(self) -> dict[str, dict[str, Any]]:
        """Tool payloads of finished child tasks this agent hasn't read via
        `await_results` yet. Persisted so a Ctrl+C or crash between a
        child finishing and the parent awaiting it doesn't throw the
        child's report away. Cancelled tasks are skipped: that child is
        'interrupted' and gets re-assigned instead."""
        out = {
            h: p
            for h, p in self._restored_results.items()
            if h not in self._read_results
        }
        for h, t in self.task_assignments.items():
            if h in self._read_results or not t.done() or t.cancelled():
                continue
            exc = t.exception()
            if exc is not None:
                out[h] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
                continue
            r = t.result()
            out[h] = (
                r.to_tool_payload()
                if isinstance(r, RunResult)
                else {"status": "done", "report": str(r)}
            )
        return out

    @classmethod
    def _rehydrate_one(cls, d: dict[str, Any], org: Org) -> Agent:
        agent = cls.__new__(cls)
        agent.org = org
        agent.id = d["id"]
        agent.name = d["name"]
        agent.role_type = d["role_type"]
        agent.system_prompt = d["system_prompt"]
        agent.parent = None  # patched by bulk_load
        agent.depth = d["depth"]
        agent.children = []  # patched by bulk_load
        agent.messages = d["messages"]
        agent.status = d["status"]
        # Whether loading changed it (then it isn't what's on disk: the next
        # save must write it, see SessionManager._resume_loaded).
        agent.changed_on_load = False
        if agent.status == "working":
            # Saved mid-run (the process died, or a save raced the
            # cancellation). Nothing is running it now: it was interrupted.
            agent.status = "interrupted"
            agent.changed_on_load = True
        # Any status: a tool call without a reply (saved mid-turn, or by an
        # older version) would make every later request fail.
        if seal_unanswered_tool_calls(agent.messages):
            agent.changed_on_load = True
        agent.task_assignments = {}
        # (Older sessions didn't save handles or unread results.)
        agent.task_targets = dict(d.get("task_targets", {}) or {})
        agent._restored_results = dict(d.get("pending_results", {}) or {})
        agent._read_results = dict(d.get("read_results", {}) or {})
        agent._usage_anchor = None
        # Sent before this process started: before every mail_mark() here.
        agent.inbox = [
            {**m, "seq": 0} for m in d.get("inbox", []) or [] if isinstance(m, dict)
        ]
        agent.files_touched = dict(d.get("files_touched", {}) or {})
        agent.deliverables = Deliverables(d.get("deliverables"))
        agent._works_on = d.get("works_on")
        agent._unanswered = bool(d.get("unanswered"))
        agent.paused = False
        agent._resume_event = None
        agent._revision = 0
        agent._init_runtime()
        agent.blocker_reason = d.get("blocker_reason", "")
        agent.blocker_needs = d.get("blocker_needs", "")
        agent.follow_ups = d.get("follow_ups", [])
        # Old snapshots predate delivery tracking; treat everything buffered
        # so far as delivered rather than re-sending it on the next result.
        agent._follow_ups_delivered = d.get(
            "follow_ups_delivered", len(agent.follow_ups)
        )
        # (An older session has none: from its whole history on, or it would
        # compact again at its first turn.)
        agent._compaction_floor = d.get("compaction_floor", len(agent.messages))
        # (None, a session from before: told at its next turn.)
        agent._told_date = d.get("told_date")
        # (None, a session from before: see knew_tools.)
        agent._told_tools = d.get("told_tools")
        # Restore compaction telemetry from the snapshot; default to a
        # zeroed-out shape so resumed sessions still track activity from
        # the new run (cumulative across resumes).
        saved_stats = d.get("compaction_stats") or {}
        agent.compaction_stats = {
            "count": int(saved_stats.get("count", 0)),
            "skipped": int(saved_stats.get("skipped", 0)),
            "failed": int(saved_stats.get("failed", 0)),
            "messages_compacted": int(saved_stats.get("messages_compacted", 0)),
            "tokens_saved": int(saved_stats.get("tokens_saved", 0)),
            "duration_ms": float(saved_stats.get("duration_ms", 0.0)),
        }
        agent.prompt_tokens = d.get("prompt_tokens", 0)
        agent.completion_tokens = d.get("completion_tokens", 0)
        agent.cached_tokens = d.get("cached_tokens", 0)
        # Where the session's scratch folders are now (the work folder; an
        # older session's paths pointed among its own files).
        agent.scratch_dir = (
            scratch_for(agent.id, root=org.scratch_root)
            if org.scratch_root
            else d["scratch_dir"]
        )
        agent.workspace_dir = org.workspace_root
        org.agents[agent.id] = agent
        return agent

    @classmethod
    def bulk_load(
        cls, agents: dict[str, dict[str, Any]], org: Org | None = None
    ) -> None:
        """Rehydrate a previously-saved set of agents into `org` (default:
        the current one), replacing whatever agents it had.

        Re-emits `spawn`/`state`/`blocked`/`deliverables` events tagged `replay=True` so
        live views (the web UI) can rebuild the tree while persistent
        consumers (event_logger -> stats.compute) can ignore the
        replays for counter purposes.
        """
        if org is None:
            org = current_org()
        org.agents.clear()
        registry = org.agents
        # Two passes: instantiate all, then patch parent/child links so order
        # doesn't matter.
        for d in agents.values():
            cls._rehydrate_one(d, org)
        # Sort by depth ASC so re-emitted spawn events arrive parent-first.
        # If a child's spawn arrived before its parent's, a live view would
        # treat the child as root (or build an incomplete tree) until
        # the parent's spawn corrected things.
        ordered = sorted(agents.values(), key=lambda d: d.get("depth", 0))
        for d in ordered:
            agent = registry[d["id"]]
            parent_id = d.get("parent_id")
            if parent_id:
                agent.parent = registry.get(parent_id)
            agent.children = [
                registry[cid] for cid in d.get("child_ids", []) if cid in registry
            ]
            agent._publish(
                "spawn",
                role_type=agent.role_type,
                parent_id=agent.parent.id if agent.parent else None,
                parent_name=agent.parent.name if agent.parent else None,
                depth=agent.depth,
                system_prompt=agent.system_prompt,
                replay=True,
            )
            agent._publish("state", status=agent.status, replay=True)
            # (With no reason it's the CEO at a question: the session's
            # prompt says so.)
            if agent.status == "blocked" and agent.blocker_reason:
                agent._publish(
                    "blocked",
                    reason=agent.blocker_reason,
                    needs=agent.blocker_needs,
                    partial_progress="",
                    replay=True,
                )
            if agent.deliverables:
                agent._publish(
                    "deliverables",
                    **agent._items_payload(agent.deliverables.items.values()),
                    replay=True,
                )

    @property
    def tools(self) -> list[dict[str, Any]]:
        if self.role_type == "worker":
            return REGISTRY.work_tools()
        tools = list(REGISTRY.management_tools())
        if self.role_type == "ceo":
            tools.extend(REGISTRY.ceo_only_tools())
        return tools

    def _emit(self, kind: str, **data: Any) -> None:
        self._revision += 1
        self._publish(kind, **data)

    def _publish(self, kind: str, **data: Any) -> None:
        """An event of this agent's, in its session's name: whoever caused
        it (the UI's thread, say), it's never left untagged and dropped."""
        event = Event(kind, self.id, self.name, data=data)  # type: ignore[arg-type]
        event.session_id = self.org.session_id or event.session_id
        BUS.publish(event)

    def save_fingerprint(self) -> tuple[Any, ...]:
        """Changes whenever this agent's saved state (`to_dict`) may have:
        a save rewrites only agents whose fingerprint moved. Every state
        change that emits an event bumps `_revision`; the rest covers
        changes that don't (a message appended, the history replaced by a
        compaction, a child's task finishing)."""
        return (
            self._revision,
            id(self.messages),
            len(self.messages),
            self.status,
            len(self.children),
            len(self.task_targets),
            len(self._read_results),
            sum(1 for t in self.task_assignments.values() if t.done()),
            len(self.inbox),
            len(self.follow_ups),
            self.prompt_tokens + self.completion_tokens,
        )

    def _set_status(self, status: Status, **extra: Any) -> None:
        if status != self.status:
            self.status_since = time.time()
        self.status = status
        self._emit("state", status=status, **extra)
        if status == "fired":
            self._items_changed(self.deliverables.end(f"{self.name} was fired"))

    def _init_runtime(self) -> None:
        """State that only lives while the process runs (not saved)."""
        self.side_tasks: set[asyncio.Task[Any]] = set()  # reply runs
        # Workspace files this run (assignment) wrote: in its result.
        self._run_files: set[str] = set()
        # The run whose report was refused for naming missing files (see
        # _missing_files_refusal).
        self._missing_refused_in: asyncio.Task[Any] | None = None
        self._release_refused_in: asyncio.Task[Any] | None = None
        # The run told that work it assigned is still going on (see
        # _running_work_refusal).
        self._work_refused_in: asyncio.Task[Any] | None = None
        # Holding at a turn boundary now (paused, or its session is: see
        # settled()).
        self._held = False
        # A model call of its own is on its way: in line, in progress, or
        # between tries (a compaction's too). Else a run that isn't settled()
        # is running a tool.
        self.at_model = False
        # That call, whether it only waits so far, and whether a pause has
        # just taken it out of the line (see _in_line).
        self._call: asyncio.Future[dict[str, Any]] | None = None
        self._waits = False
        self._left_line = False
        # How long it has held in all (not a compaction's time, say).
        self._held_seconds = 0.0
        # Workspace files as this agent last saw them (read or wrote):
        # path -> (mtime, size). Not saved: after a resume the overwrite
        # warning errs on the side of warning, until it reads or writes the
        # file again. (Set here, not in __init__: a resumed agent had none,
        # and was warned at every version of its own file.)
        self.workspace_stamps: dict[str, tuple[int, int]] = {}
        self._mail_event: asyncio.Event | None = None
        # The one run of this agent that's scheduled or running (assigned
        # work, or an answer to a message), claimed the moment it's
        # created -- before its first line runs -- so nothing can start a
        # second run of the same agent in the meantime. (The CEO's runs
        # come from the session runner and show as status 'working'.)
        self._run_task: asyncio.Task[Any] | None = None
        self._run_answering = False
        # During a reply run: how many mail-started runs led to it (see
        # _MAX_MAIL_HOPS), 0 in any other.
        self._mail_hops = 0
        # During a reply run: who the reply goes to (None: the user).
        self._answering_to: Agent | None = None
        self.current_task = ""
        self.status_since = time.time()
        # Its tool calls so far that were work, and the messages it sent each
        # agent since either of them last did any: id -> (its _acts, theirs,
        # how many). See _MAX_TALK.
        self._acts = 0
        self._talk: dict[str, tuple[int, int, int]] = {}
        # (tool, when, short args) of the last tool call; for check_status
        self.last_tool: tuple[str, float, str] | None = None
        self.last_said = ""
        # Agent ids this one is blocked on in await_results.
        self.waiting_on: list[str] = []
        # wait_for_messages: the waits it has begun, and whether one is going
        # on; its manager's await_results is told of each (once), and woken
        # by `_team_waiting` when one starts.
        self._mail_waits = 0
        self._in_mail_wait = False
        self._mail_wait_since = 0.0
        self._team_waiting: asyncio.Event | None = None
        # Child id -> the wait of theirs await_results last reported.
        self._mail_waits_reported: dict[str, int] = {}
        # The date it was last told (its system prompt has it): _tell_date.
        self._told_date: str | None = today()
        # Its tools as it last knew them (name -> schema hash): _tell_tools.
        self._told_tools: dict[str, str] | None = self._own_tools()
        # Where in its history the task it was just given is, until its first
        # turn: the finished work before it may be compacted (_maybe_compact).
        self._new_task_at: int | None = None
        # Compactions that failed in a row, and the history length the next
        # attempt waits for (see _maybe_compact).
        self._compaction_failures = 0
        self._compaction_retry_at = 0
        # compaction_stats when the current run began (see _result).
        self._run_compaction_base: dict[str, int | float] = {}
        # Agents this one messaged and hasn't heard back from (id -> when).
        self._awaiting: dict[str, float] = {}
        # Who it was told about when it tried to end its turn without their
        # answers: trying again with the same ones ends it anyway.
        self._warned_unanswered: frozenset[str] = frozenset()
        # The run whose placeholder report was refused (see _placeholder_refusal).
        self._placeholder_refused_in: asyncio.Task[Any] | None = None
        # Work assigned while answering a message, and the reply run told of
        # it (see _reply_work_refusal).
        self._reply_assigned: set[str] = set()
        self._reply_work_refused_in: asyncio.Task[Any] | None = None
        # The newest mail an ending of the turn was refused for (see
        # _unread_mail_refusal).
        self._mail_refused_seq = 0
        # During a reply run: the status the agent had before it.
        self._status_before_reply: str | None = None
        # Bumped when something happens an agent may be waiting for: mail,
        # a task of its team finishing (see the turn limit in run()).
        self._news = 0

    def _result(self, **kwargs: Any) -> RunResult:
        """Build a RunResult with THIS agent's compaction telemetry attached.

        Single source of truth so every return path in `run()` exposes
        the per-agent compaction stats. The parent (via
        `await_results` -> `RunResult.to_tool_payload`) sees the same
        snapshot regardless of which exit branch fired.
        """
        # Since this run (this assignment) began: the parent is reading about
        # this task, not the agent's whole life. (The saved stats stay
        # cumulative.)
        base = self._run_compaction_base
        stats = {k: v - base.get(k, 0) for k, v in self.compaction_stats.items()}
        return RunResult(
            compaction_stats=stats, files_written=sorted(self._run_files), **kwargs
        )

    def _take_follow_ups(self) -> list[dict[str, Any]]:
        """Follow-ups buffered since the last RunResult, marking them
        delivered. `self.follow_ups` itself stays cumulative (web UI and
        artifacts show the full list)."""
        fresh = list(self.follow_ups[self._follow_ups_delivered :])
        self._follow_ups_delivered = len(self.follow_ups)
        return fresh

    def _known_prompt_tokens(self) -> int:
        """Prompt size anchored on the provider's reported `prompt_tokens`
        for the last call, plus a heuristic for messages appended since.
        Includes tool schemas and the provider's real tokenizer, which the
        chars/3 heuristic over `messages` alone misses. 0 if unknown."""
        if self._usage_anchor is None:
            return 0
        sent_len, prompt_tokens = self._usage_anchor
        if sent_len > len(self.messages):
            return 0
        return prompt_tokens + count_tokens(self.messages[sent_len:])

    def _tell_date(self) -> None:
        """Tell the agent when the day has changed since it was last told: a
        session goes on for days, and its system prompt has the first one's
        date. (A message of its own: what's in the history stays as it is.)"""
        now = today()
        if now != self._told_date:
            self._told_date = now
            self._add_note(f"{DATE_NOTE_PREFIX}{now}.]")

    def _own_tools(
        self, signature: dict[str, dict[str, str]] | None = None
    ) -> dict[str, str]:
        """This agent's tools, name -> schema hash: as they are, or as they
        were when a session was saved with this `signature` (a kind it doesn't
        have: as they are)."""
        kinds: tuple[Literal["management", "work", "ceo"], ...] = ("management",)
        if self.role_type == "worker":
            kinds = ("work",)
        elif self.role_type == "ceo":
            kinds = ("management", "ceo")
        own: dict[str, str] = {}
        for kind in kinds:
            saved = (signature or {}).get(kind)
            own.update(REGISTRY.signature(kind) if saved is None else saved)
        return own

    def knew_tools(self, signature: dict[str, dict[str, str]]) -> None:
        """Loaded from a session saved before agents kept what they know of
        their tools: they knew those of that save (its `tool_signature`)."""
        if self._told_tools is None:
            self._told_tools = self._own_tools(signature)
            if self._told_tools != self._own_tools():
                # Saved even if it doesn't run: the session's next save has
                # today's tools, and it would never be told.
                self.changed_on_load = True

    def _tell_tools(self) -> None:
        """Tell the agent when its tools have changed since it was last told
        (TaskGenie was updated, an MCP server came or went): its own, once, at
        its next turn, whether it was working, waiting or idle then."""
        then, now = self._told_tools, self._own_tools()
        if then != now:
            self._told_tools = now
            if then is not None:
                self._add_note(tools_note(then, now))

    def _add_note(self, text: str) -> None:
        """Say something of the harness's own to the agent, as a message. A
        compaction keeps the latest instruction word for word, so a note must
        not look like one: `archivist.is_instruction` knows its opening."""
        note = {"role": "user", "content": text}
        if is_instruction(note):
            raise ValueError(
                f"a compaction would take this note for the agent's task: {text[:80]!r} "
                "(give archivist.is_instruction its opening)"
            )
        self.messages.append(note)

    def _long_history_before(self, task_at: int | None) -> bool:
        """Whether an agent just given a new task (at `task_at` in its
        history) has enough history from before it to compact that first.
        Carried along, it's read again with every step of the new task, and
        compacted in the middle of it. What an earlier compaction left doesn't
        count, or it would be compacted again with each task."""
        limit = CONFIG.compact_between_tasks_tokens
        if task_at is None or not limit or not CONFIG.compact_at_pct:
            return False
        limit = min(limit, CONFIG.ctx_window_tokens // 4)
        start = max(2, self._compaction_floor)  # (after its prompt and first task)
        return count_tokens(self.messages[start:task_at]) >= limit

    async def _maybe_compact(
        self, force: bool = False, *, after_cut_off: bool = False
    ) -> bool:
        """If the message history is approaching the context window,
        compact it: the agent summarises itself in its own conversation
        (cache-friendly; see archivist.compact_messages) and the summary
        replaces the older history.

        `force=True` runs compaction unconditionally (used for reactive
        recovery after a context-length error from the API). The agent's
        own request doesn't fit then, so the Archivist writes the summary.

        `after_cut_off=True`: its last reply was cut off at the output
        limit (thinking in circles, likelier the longer the history), so a
        history over _CUT_OFF_COMPACT_AT_PCT of the window is compacted
        before it tries again.

        An agent just given a new task (`_new_task_at`) compacts a long
        history of its earlier ones before it starts
        (`_long_history_before`), rather than in the middle of it.

        Returns True if compaction actually shrank the history.

        Emits `compaction_start` / `compaction_end` events on BUS so the
        web UI can surface compaction activity on THIS agent. The
        archivist function itself no longer publishes anything to the
        bus. We use try/finally so `compaction_end` ALWAYS lands once
        `compaction_start` has fired -- otherwise a CancelledError mid-
        compact (e.g. parent fires this agent via `_tool_fire` -> task
        cancel) would leave the UI showing "compacting..." forever.

        Floor advancement policy:
          - Genuine no-op (CompactionSkipped: history structure prevents
            compaction)     -> advance floor; don't retry every turn.
          - Transient failure (CompactionTransientFailure: LLM blip)
                            -> DO NOT advance; retry on next threshold cross.
          - Success         -> advance floor to new len.
        """
        new_task_at, self._new_task_at = self._new_task_at, None
        between_tasks = False
        if not force:
            at_pct = CONFIG.compact_at_pct
            if after_cut_off:
                # (Never above the usual mark; 0 still turns compaction off.)
                at_pct = min(at_pct, _CUT_OFF_COMPACT_AT_PCT)
            between_tasks = self._long_history_before(new_task_at)
            if not between_tasks and not should_compact(
                self.messages,
                CONFIG.ctx_window_tokens,
                at_pct,
                tools=self.tools,
                known_tokens=self._known_prompt_tokens(),
            ):
                return False
            # Repeat-compaction guard: if we compacted recently and only a
            # couple of new messages have been added since, skip. Stops a
            # feedback loop where the first compact couldn't bring the
            # history below threshold (large tool results stay verbatim)
            # and every subsequent turn runs another archivist LLM call.
            if len(self.messages) - self._compaction_floor < 4:
                return False
            # Backing off after failures (the model or the Archivist kept
            # failing): each attempt can be several calls, some re-reading
            # the whole history uncached, so not every turn.
            if len(self.messages) < self._compaction_retry_at:
                return False
        before = len(self.messages)
        before_tokens = count_tokens(self.messages)
        mode = "archivist" if force else "self"
        # (Tagged, to tell in the log whether these compactions helped.)
        why = {"after_cut_off": True} if after_cut_off else {}
        keep_recent = CONFIG.compact_keep_recent
        if between_tasks and new_task_at is not None:
            why["between_tasks"] = True
            # The new task and all that came after it, and the end of the last
            # one: its report.
            keep_recent += before - new_task_at - 1
        self._emit(
            "compaction_start",
            before_messages=before,
            before_tokens=before_tokens,
            keep_recent=keep_recent,
            mode=mode,
            **why,
        )
        start, held = time.perf_counter(), self._held_seconds
        end_payload: dict[str, Any] = {
            "before_messages": before,
            "before_tokens": before_tokens,
            "by": mode,
            **why,
        }
        outcome_info: dict[str, Any] = {}
        # Tracks which compaction_stats bucket to bump in the finally
        # block. "failed" is the conservative default so an
        # unanticipated exception bubbling out of compact_messages still
        # registers (rather than silently zeroing the stats).
        outcome: str = "failed"
        new_messages_len = before
        after_tokens: int | None = None
        self.at_model = True  # (until it has its summary, whoever writes it)
        try:
            try:
                new_messages = await compact_messages(
                    self.name,
                    self.messages,
                    keep_recent=keep_recent,
                    agent_id=self.id,
                    in_context=None if force else self._compaction_chat,
                    facts=self._compaction_facts(),
                    outcome=outcome_info,
                    # Only after an overflow: big recent results go to scratch.
                    spill_dir=self.scratch_dir if force else None,
                    # What it replaces is kept there, in files.
                    history_dir=self.scratch_dir,
                    number=int(self.compaction_stats["count"]) + 1,
                    between_tasks=between_tasks,
                    in_line=self._in_line,
                )
                end_payload["by"] = outcome_info.get("by", mode)
            except CompactionSkipped as e:
                # Structural no-op -- advance floor so we don't keep
                # invoking the archivist on the same history every
                # turn.
                self._compaction_floor = len(self.messages)
                end_payload.update(
                    success=False,
                    reason=f"skipped: {e.reason}",
                    after_messages=before,
                )
                outcome = "skipped"
                return False
            except CompactionTransientFailure as e:
                # Transient failure -- don't advance the floor, but back off:
                # the next try waits for 8, 16, ... 128 more messages.
                self._compaction_failures += 1
                self._compaction_retry_at = len(self.messages) + 4 * 2 ** min(
                    self._compaction_failures, 5
                )
                end_payload.update(
                    success=False,
                    reason=f"transient: {e.reason}",
                    after_messages=before,
                )
                outcome = "failed"
                return False
            # The summary's length is the model's call, so nothing
            # guarantees the result is smaller. Fewer messages isn't
            # enough: a summary as long as what it replaced would burn an
            # LLM call and lose the verbatim originals for no context
            # gained. Keep the original history and treat it as skipped.
            # (As many messages is fine: big results may only have gone to
            # scratch, in an agent's first turn.)
            new_tokens = count_tokens(new_messages)
            if new_tokens >= before_tokens:
                self._compaction_floor = len(self.messages)
                end_payload.update(
                    success=False,
                    reason=(
                        "the summary didn't shrink the history "
                        f"({before_tokens} -> {new_tokens} est. tokens)"
                    ),
                    after_messages=len(new_messages),
                )
                outcome = "skipped"
                return False
            self.messages = new_messages
            self._usage_anchor = None  # history replaced; old count is stale
            self._compaction_floor = len(self.messages)
            self._compaction_failures = 0
            self._compaction_retry_at = 0
            new_messages_len = len(new_messages)
            after_tokens = count_tokens(self.messages)
            logger.info(
                f"Agent {self.name} compaction: {before} -> {new_messages_len} messages"
            )
            end_payload.update(
                success=True,
                after_messages=new_messages_len,
                after_tokens=after_tokens,
            )
            outcome = "success"
            return True
        finally:
            self.at_model = False
            for call in outcome_info.get("archivist_calls", []):
                self._count_archivist_call(call)
            # (Not a pause it held through before its request went out.)
            held = self._held_seconds - held
            duration_ms = (time.perf_counter() - start - held) * 1000
            end_payload["duration_ms"] = duration_ms
            # Tally for the parent-visible telemetry. duration_ms is
            # cumulative across every attempt (success/skipped/failed)
            # because the wall-time cost was incurred either way.
            self.compaction_stats["duration_ms"] += duration_ms
            if outcome == "success":
                self.compaction_stats["count"] += 1
                self.compaction_stats["messages_compacted"] += before - new_messages_len
                if after_tokens is not None:
                    self.compaction_stats["tokens_saved"] += max(
                        0, before_tokens - after_tokens
                    )
            elif outcome == "skipped":
                self.compaction_stats["skipped"] += 1
            else:
                self.compaction_stats["failed"] += 1
            self._emit("compaction_end", **end_payload)

    # How long an ending agent waits for its team's tasks to stop.
    _DRAIN_TIMEOUT_SECONDS: float = 2.0

    async def _drain_pending_assignments(self) -> None:
        """Cancel and await any in-flight child tasks that weren't
        explicitly awaited via `_tool_await_results`.

        Called from `run()`'s finally ONLY on terminal returns
        (done / error / exhausted). Question/blocked returns are
        inter-turn pauses where the parent will re-invoke `run()` and
        expects child handles to still be awaitable -- draining there
        would convert in-flight work into 'cancelled' on resume.

        Cancelled itself meanwhile (Ctrl+C, its parent fired it), it stops
        waiting and says so; they go on unwinding.
        """
        pending = [t for t in self.task_assignments.values() if not t.done()]
        # Finishing ends its team's work too: tasks left running under a
        # manager of its that paused (a blocked sub-manager's workers --
        # pauses don't drain) and answers in progress. (Only the CEO did:
        # a manager finishing left them using slots and the workspace
        # until the CEO's turn ended.)
        pending += [
            t
            for member in _subtree(self)[1:]
            for t in [*member.task_assignments.values(), *member.side_tasks]
            if not t.done()
        ]
        if pending:
            await cancel_and_wait(pending, self._DRAIN_TIMEOUT_SECONDS)

    # Run kinds that mean the agent is FINISHED -- terminal exits where
    # the parent will not call `run()` again on this agent (or, if it
    # does via rehire, will reset the message history). Drain on these.
    # Question and blocked are PAUSES: the same parent will re-invoke
    # run() after the user responds, expecting pending child tasks to
    # still be awaitable.
    _TERMINAL_KINDS = frozenset({"done", "error", "exhausted"})

    async def run(self, task: str, *, answering: bool = False) -> RunResult:
        """`_run_turns`, and when a worker's run ends (however), a commit of
        the workspace's history (versions.py): what it changed, under its
        name."""
        self._one_run()
        try:
            return await self._run_turns(task, answering=answering)
        finally:
            # Its background jobs (start_job) end with its run, however.
            jobs.stop_agent(self.id)
            versions = getattr(self.org, "versions", None)
            if versions is not None and self.role_type == "worker":
                versions.request(self, _as_text(task))

    async def _run_turns(self, task: str, *, answering: bool = False) -> RunResult:
        """Execute the agent loop: narrate, call LLM, dispatch tools, repeat until terminal.

        `answering`: a short run to answer a message while the agent is
        between assignments (see `_start_reply_run`). Afterwards the agent
        is back where it was -- same status and task (but done, if it says
        it finished a task that was cut off or blocked: `_finishes_task`, and
        then as at any task's end) -- and the work its team still has running
        is left alone (no drain)."""
        logger.debug(f"Agent {self.name} starting run")
        # Always text: a task that arrived as an object would sit in a
        # message's `content` and fail every later request (servers want a
        # string there).
        task = whole_text(_as_text(task))
        before = (self.status, self.current_task)
        base_before = self._run_compaction_base
        self._run_compaction_base = dict(self.compaction_stats)
        files_before, self._run_files = self._run_files, set()
        if self._unanswered:
            self._add_note(NEVER_ANSWERED_NOTE)
        self._unanswered = answering
        self.messages.append({"role": "user", "content": task})
        # (Not a message to answer, nor the answer or help it was waiting for:
        # with those it goes on with what it was doing.)
        between_tasks = not answering and before[0] != "blocked"
        self._new_task_at = len(self.messages) - 1 if between_tasks else None
        self.current_task = task
        if not answering:
            # What stopped it before has been dealt with: kept, a resumed
            # session showed it again (the CEO's question under a blocker
            # answered long ago).
            self.blocker_reason = self.blocker_needs = ""
        # (A reply run: tagged, so the view keeps a blocker or question it
        # isn't answering -- it goes back to it after.)
        self._set_status("working", task=task, **({"reply": True} if answering else {}))
        if answering:
            self._status_before_reply = before[0]
            try:
                result = await self._run_body(drain=False)
                self._unanswered = result.kind in ("error", "exhausted")
                if result.finished_task:
                    result.files_written = sorted(files_before | self._run_files)
                    await self._drain_pending_assignments()
                return result
            finally:
                back_to = self._status_before_reply
                self._status_before_reply = None
                # Back to the assignment's counts (and its files: a reply's
                # are its own).
                self._run_compaction_base = base_before
                self._run_files = files_before | self._run_files
                if self.status != "fired":
                    self.current_task = before[1]
                    # With the task, or views keep showing the message
                    # that was answered as what the agent is doing.
                    self._set_status(back_to, task=before[1], restored=True)
        return await self._run_body()

    async def resume_paused(
        self, task: str, waits: list[dict[str, Any]], note: str | None
    ) -> RunResult:
        """Its run again after a restart, where the session's pause left it
        (runner.reattach_paused_runs): `waits`, the `await_results` /
        `wait_for_messages` calls it was in, run again; or none (it was
        between turns), and `note` tells it to carry on. Its history is
        already as it was at the pause (`restore_paused_history`)."""
        self._one_run()
        try:
            task = _as_text(task)
            self.current_task = task
            self._run_compaction_base = dict(self.compaction_stats)
            self._run_files = set()
            # (Not after its task: held before its first call, it has
            # nothing to carry on from.)
            if note and self.messages and self.messages[-1].get("role") != "user":
                self._add_note(note)
            self._set_status("working", task=task, restored=True)
            return await self._run_body(waits=waits)
        finally:
            jobs.stop_agent(self.id)
            versions = getattr(self.org, "versions", None)
            if versions is not None and self.role_type == "worker":
                versions.request(self, task)

    def restore_paused_history(self, at: Any) -> list[dict[str, Any]] | None:
        """Its history as it was when the session was paused, `at` messages
        long: what came after is only the replies a Stop gave the calls it
        was waiting in ("interrupted"). Returns those calls -- to make again
        (`resume_paused`) -- or [] if it was between turns; None, with the
        history untouched, if it isn't like that (then it's resumed the
        usual way: interrupted)."""
        messages = self.messages
        if not isinstance(at, int) or not 0 < at <= len(messages):
            return None
        tail = messages[at:]
        start = next(
            (
                i
                for i in range(at - 1, -1, -1)
                if messages[i].get("role") == "assistant"
                and messages[i].get("tool_calls")
            ),
            None,
        )
        answered = (
            set()
            if start is None
            else {
                m.get("tool_call_id")
                for m in messages[start + 1 : at]
                if m.get("role") == "tool"
            }
        )
        open_calls = [
            {
                "id": tc.get("id"),
                "name": (tc.get("function") or {}).get("name", ""),
                "arguments": (tc.get("function") or {}).get("arguments") or "",
            }
            for tc in (messages[start].get("tool_calls") if start is not None else [])
            or []
            if tc.get("id") not in answered
        ]
        # Only a batch's last messages were waiting: its replies all there
        # but for the waits.
        if start is not None and any(
            m.get("role") != "tool" for m in messages[start + 1 : at]
        ):
            open_calls = []
        if not open_calls:
            return [] if not tail else None
        ids = {c["id"] for c in open_calls}
        if any(c["name"] not in _WAIT_TOOLS for c in open_calls) or any(
            m.get("role") != "tool" or m.get("tool_call_id") not in ids for m in tail
        ):
            return None
        if tail:
            self.messages = messages[:at]  # (a new list: the journal rewrites it)
        return open_calls

    async def _finish_waits(self, calls: list[dict[str, Any]]) -> None:
        """Make the waits it was in when its session was paused again, each
        reply going in as their calls' replies (see `resume_paused`)."""
        for i, call in enumerate(calls):
            name = call["name"]
            try:
                args = json.loads(call["arguments"]) if call["arguments"] else {}
            except ValueError:
                args = {}
            if not isinstance(args, dict):
                args = {}
            args, _problem = _fit_args(name, args)
            self._emit("tool_call", tool=name, args=args)
            try:
                result = await self._execute_tool(name, args)
            except asyncio.CancelledError:
                for j, rest in enumerate(calls[i:]):
                    self.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": rest["id"],
                            "content": _interrupted_tool_note(rest["name"])
                            if j == 0
                            else "[skipped: the run was stopped before this tool "
                            "call ran]",
                        }
                    )
                raise
            except Exception as e:  # noqa: BLE001 -- reported to the agent, as in the loop
                result = f"[tool_error] {type(e).__name__}: {e}"
                self._emit("error", message=str(result))
            await self._store_tool_result(call["id"], name, args, result, 0)

    async def _run_body(
        self, *, drain: bool = True, waits: list[dict[str, Any]] | None = None
    ) -> RunResult:
        result: RunResult | None = None
        try:
            result = await self._run_loop(waits)
            return result
        except BaseException as exc:
            # Without this clause, an unhandled exception bubbling out
            # of _run_loop would leave self.status='working' permanently;
            # the parent / web UI would see the agent stuck. Transition to a
            # terminal state BEFORE re-raising so observers see it.
            # CancelledError is intentionally re-raised: the caller
            # (typically _tool_await_results or _run_session) owns the
            # cancellation semantics.
            # Whatever stopped it, and wherever: every tool call it made gets
            # a reply, or its next request (a re-assign, a resume) is
            # refused by the server. _run_loop seals what it can; this
            # catches the rest (a cancel during an await outside its guard).
            seal_unanswered_tool_calls(self.messages)
            try:
                if isinstance(exc, asyncio.CancelledError):
                    # Stopped from outside (Ctrl+C, parent finished without
                    # awaiting us) -- not a failure. A 'fired' status set by
                    # _tool_fire before it cancelled us is kept.
                    if self.status != "fired":
                        self._set_status("interrupted")
                else:
                    self._set_status("error", error=f"{type(exc).__name__}: {exc}")
            except Exception:  # noqa: BLE001, S110 -- an emit failure must not mask the original exception
                pass  # _set_status emit failure must not mask the original
            raise
        finally:
            # Only sweep on terminal exits. Inter-turn pauses (question /
            # blocked) leave child tasks alive so the next run() can
            # await them. result is None iff an exception is propagating;
            # treat that as terminal too (the agent isn't coming back).
            if drain and (result is None or result.kind in self._TERMINAL_KINDS):
                await self._drain_pending_assignments()

    async def _call_llm(
        self,
        messages: list[dict[str, Any]] | None = None,
        *,
        label: str | None = None,
    ) -> dict[str, Any]:
        """One LLM round-trip, streamed into the live hub so the web UI can
        show the reply as it's generated. `messages` defaults to the
        history; the tools, model and lane are always this agent's, so
        every request it makes shares one cacheable prefix."""

        async def ask(on_wait: WaitCallback | None) -> dict[str, Any]:
            LIVE.begin(self.id, self.name)
            try:
                return await LLM.chat(
                    self.messages if messages is None else messages,
                    tools=self.tools,
                    model_override=self._model_override,
                    on_delta=self._on_live_delta,
                    lane=lane_for_role(self.role_type),
                    agent_id=self.id,
                    label=label or self.name,
                    on_wait=on_wait,
                )
            finally:
                LIVE.end(self.id)

        # (A turn's call: held, it's back at the turn boundary, and goes on
        # with what came meanwhile. Not a compaction's: its history is being
        # replaced as it was.)
        return await self._in_line(ask, turn=messages is None)

    async def _in_line(
        self,
        call: Callable[[WaitCallback | None], Awaitable[dict[str, Any]]],
        *,
        turn: bool = False,
    ) -> dict[str, Any]:
        """Make a model call. While it waits (in line for a slot, for a
        server that's down), a pause takes it out of the line and holds the
        agent here (`leave_line`): nothing was sent, so nothing is lost; the
        call is made again once the pause ends. A session of hundreds of
        agents was "pausing" until each had had its turn, and one whose
        server was down until that came back."""
        before, self.at_model = self.at_model, True
        try:
            while True:
                if self._holding_here():
                    await self._hold()
                    if turn:
                        self._tell_date()
                        self._deliver_mail()
                self._waits = self._left_line = False
                self._call = asyncio.ensure_future(call(self._on_wait))
                try:
                    return await self._call
                except (asyncio.CancelledError, Exception):
                    # (An error, if it gave up waiting at that very moment:
                    # it tries again after the pause all the same.)
                    me = asyncio.current_task()
                    if not self._left_line or (me is not None and me.cancelling()):
                        raise
                finally:
                    self._call = None
        finally:
            self.at_model = before

    def _on_wait(self, waits: bool) -> None:
        """The model client: the call waits now, or its request goes out."""
        self._waits = waits
        self.leave_line()

    def leave_line(self) -> None:
        """Paused, with a model call that's only waiting: it holds now."""
        if self._waits and self._call is not None and self._holding_here():
            self._waits, self._left_line = False, True
            self._call.cancel()

    def hold_now(self) -> None:
        """A pause has begun (its own, or its session's): what doesn't wait
        for its next turn boundary."""
        self.leave_line()
        self._pause_jobs()

    def _pause_jobs(self) -> None:
        """Paused while in `wait_for_messages`: its background jobs stop now
        (jobs don't survive a pause), not once that wait is over -- until
        then it counts as holding, and they went on writing files."""
        if self._in_mail_wait and self._holding_here():
            jobs.stop_agent(self.id, jobs.PAUSE_REASON)

    async def _compaction_chat(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        """The agent's own call for its compaction summary: its normal
        request plus the instruction (see archivist.compact_messages).
        Counted like any other call it makes."""
        response = await self._call_llm(messages, label=f"{self.name} (compacting)")
        usage = response.get("usage") or {}
        self._emit(
            "llm_call",
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            duration_ms=response.get("duration_ms", 0.0),
            queued_ms=response.get("queued_ms", 0.0),
            answer_ms=response.get("answer_ms"),
            finish_reason=response.get("finish_reason"),
            reasoning=response.get("reasoning", "") or "",
            purpose="compaction",
            cached_tokens=usage.get("cached_tokens", 0),
        )
        self._count_usage(usage)
        return response

    def _count_archivist_call(self, response: dict[str, Any]) -> None:
        """An Archivist call made for this agent: in its stats, its tokens
        and the session's budget, like its own calls."""
        usage = response.get("usage") or {}
        self._emit(
            "llm_call",
            prompt_tokens=usage.get("prompt_tokens", 0),
            completion_tokens=usage.get("completion_tokens", 0),
            duration_ms=response.get("duration_ms", 0.0),
            queued_ms=response.get("queued_ms", 0.0),
            answer_ms=response.get("answer_ms"),
            finish_reason=response.get("finish_reason"),
            purpose="archivist",
            cached_tokens=usage.get("cached_tokens", 0),
        )
        self._count_usage(usage)

    def _compaction_facts(self) -> str:
        """What the harness knows for certain, for the summary a compaction
        writes: a model summarising itself can drop or soften these, and a
        manager that forgets a running task handle loses that work."""
        lines: list[str] = []

        def who(handle: str) -> str:
            target = self.org.agents.get(self.task_targets.get(handle, ""))
            return f"{target.name} (id {target.id})" if target else "?"

        running = [h for h, t in self.task_assignments.items() if not t.done()]
        if running:
            lines.append(
                "Task handles still running -- `await_results` them: "
                + ", ".join(f"{h} -> {who(h)}" for h in running)
            )
        unread = sorted(self._undelivered_results())
        if unread:
            lines.append(
                "Finished, results not read yet -- `await_results` them: "
                + ", ".join(f"{h} -> {who(h)}" for h in unread)
            )
        if self.children:
            lines.append(
                "Your team: "
                + "; ".join(
                    f"{c.name} ({c.role_type}, id {c.id}): {c.status}"
                    for c in self.children
                )
            )
        if self.deliverables:
            done, total = self.deliverables.counts()
            lines.append(
                f"Your `deliverables`, {done} of {total} done: "
                + self.deliverables.brief()
            )
        if saved := [
            (h, r["report"]) for h, r in self._read_results.items() if r["report"]
        ]:
            lines.append(
                "Reports you received, saved in your scratch (`read_file`): "
                + ", ".join(f"{h} -> {rel}" for h, rel in saved[-20:])
            )
        for where in ("workspace", "scratch"):
            paths = sorted(p for p, w in self.files_touched.items() if w == where)
            if paths:
                lines.append(f"Files you wrote ({where}): " + ", ".join(paths))
        return "\n".join(f"- {line}" for line in lines)

    def _on_live_delta(self, delta: dict[str, Any]) -> None:
        LIVE.delta(self.id, delta)

    # -- user controls (web UI) -------------------------------------------

    # -- mail -----------------------------------------------------------------
    #
    # Every agent has a mailbox (`inbox`): messages from the user and from
    # other agents (`message`). Mail is read at the start of the agent's next
    # turn, and it wakes an agent that's waiting -- in `await_results` or
    # `wait_for_messages` -- so a manager blocked on its team still answers.
    # An idle agent (between assignments) that gets a message from another
    # agent is woken just to answer it: a short run whose `complete` report
    # goes back to the sender as a reply.

    def post_user_message(self, text: str) -> str:
        """A message the user typed: an idle agent is woken to answer it (not
        the CEO: its session starts a turn with it). Returns when it'll be
        read."""
        return self._post(text)

    def post_notice(self, text: str) -> str:
        """Queue what the harness says on the user's behalf (a fire's
        explanation): never taken for something the user typed, such as
        their next follow-up (SessionRunner._take_parked_messages)."""
        return self._post(text, notice=True)

    def _post(self, text: str, *, notice: bool = False) -> str:
        text = whole_text(text)
        self._emit("user_message", text=text, delivered=False, notice=notice)
        entry: dict[str, Any] = {
            "text": text,
            "ts": time.time(),
            "seq": next(_MAIL_SEQ),
        }
        if notice:
            entry["notice"] = True
        return {
            "woken": "now: it answers you in the conversation",
            "busy": "next turn",
            "parked": "when it next runs",
        }[self._take_mail(entry)]

    def receive_mail(self, text: str, sender: Agent, *, reply: bool = False) -> str:
        """Deliver a message from another agent: "busy" (it's read at the
        next step), "woken" (it was idle, and runs to answer it) or "parked"
        (read when it next runs)."""
        # Whatever they send, they've answered.
        self._awaiting.pop(sender.id, None)
        entry: dict[str, Any] = {
            "text": text,
            "ts": time.time(),
            "seq": next(_MAIL_SEQ),
            "from_id": sender.id,
            "from_name": sender.name,
            "reply": reply,
            "hops": sender._mail_hops + (not sender._is_ancestor_of(self)),
        }
        return self._take_mail(entry)

    def _take_mail(self, entry: dict[str, Any]) -> str:
        if not self._busy() and self._wakes(entry):
            self._start_reply_run(entry)
            return "woken"
        self.inbox.append(entry)
        if self._mail_now():  # (else it's for the CEO's next turn)
            self._wake()
        return "busy" if self._busy() else "parked"

    def _wakes(self, entry: dict[str, Any]) -> bool:
        """Whether a piece of mail starts a run of this agent, idle, to answer
        it. A reply never does, nor a message at the end of a chain of
        mail-started runs (_MAX_MAIL_HOPS): two agents would wake each other
        forever. (It was: no message from such a run, but down the team. In a
        company where everyone was answering someone, nobody could wake an
        idle lead: nine messages waited for it to be given work.)"""
        if self.status == "fired" or entry.get("reply") or entry.get("notice"):
            return False
        if self.role_type == "ceo" and not entry.get("from_id"):
            return False  # (the user's: its session starts a turn with it)
        if sender_id := entry.get("from_id"):
            sender = self.org.agents.get(sender_id)
            if sender is None or sender.status == "fired":
                return False  # (nobody to answer)
        return entry.get("hops", 0) <= _MAX_MAIL_HOPS

    def wake_for_mail(self) -> None:
        """A run just ended, and mail that came as it did -- after its last
        look -- would lie unread until the next, though its sender was told
        it's read at the next step: answer it now. (The CEO's session says
        when: not once its turn is over, and its team stopped with it.)"""
        if self._busy():
            return
        for entry in self.inbox:
            if self._wakes(entry):
                self.inbox.remove(entry)
                self._start_reply_run(entry)  # (the rest is read in it)
                return

    def _blocker_text(self, reason: str, needs: str, partial: str) -> str:
        text = f"[Blocker] {self.name} is blocked: {reason}"
        if needs:
            text += f"\nIt needs: {needs}"
        if partial:
            text += f"\nDone so far: {partial}"
        return text[:MAX_MESSAGE_CHARS]

    def _mail_blocker_to_parent(self, reason: str, needs: str, partial: str) -> None:
        """A blocker reaches the lead as mail, so a manager waiting on
        something else (or idle) hears of it now, not when it next looks. The
        result `await_results` hands back says the same."""
        parent = self.parent
        if parent is None or parent.status == "fired":
            return
        if parent is self._answering_to:
            return  # (the reply it's writing them says it: see _start_reply_run)
        text = self._blocker_text(reason, needs, partial)
        self._emit("mail", to_id=parent.id, to_name=parent.name, text=text)
        parent.receive_mail(text, self)

    def _cancel_side_tasks(self) -> None:
        """Stop a reply this agent is in the middle of (it was fired)."""
        for t in list(self.side_tasks):
            t.cancel()

    def _busy(self) -> bool:
        owned = self._run_task is not None and not self._run_task.done()
        return owned or self.status == "working"

    @property
    def _in_reply_run(self) -> bool:
        return (
            self._run_answering
            and self._run_task is not None
            and not self._run_task.done()
        )

    def _child_finished(self, task: asyncio.Task[Any]) -> None:
        self._news += 1
        self._task_ended(task.get_name(), task)

    def _task_ended(self, handle: str, task: asyncio.Task[Any]) -> None:
        """What it was assigned for isn't being worked on any more."""
        how = "stopped"
        if not task.cancelled() and task.exception() is None:
            kind = getattr(task.result(), "kind", "done")
            how = {"done": "finished", "blocked": "blocked"}.get(kind, "stopped")
        self._items_changed(self.deliverables.ended(handle, how))

    def _items_changed(self, items: Iterable[Item]) -> None:
        """Items of this agent's list changed: the UI shows them."""
        items = list(items)
        if items:
            self._emit("deliverables", **self._items_payload(items))

    def _items_payload(self, items: Iterable[Item]) -> dict[str, Any]:
        done, total = self.deliverables.counts()
        return {"items": [i.public() for i in items], "done": done, "total": total}

    def _one_run(self) -> None:
        """Refuse a run while another is going (or about to: `_own_run`). Two
        would interleave their messages and leave tool calls unanswered."""
        running = self._run_task
        if running not in (None, asyncio.current_task()) and not running.done():
            raise RuntimeError(f"{self.name} is already running (check _busy() first)")

    def _own_run(
        self, task: asyncio.Task[Any], *, answering: bool = False, hops: int = 0
    ) -> None:
        """Make `task` this agent's run (see `_run_task`)."""
        self._run_task = task
        self._run_answering = answering
        self._mail_hops = hops

        def release(done: asyncio.Task[Any]) -> None:
            if self._run_task is done:
                self._run_task = None
                self._run_answering = False
                self._mail_hops = 0
                if not done.cancelled() and self.role_type != "ceo":
                    self.wake_for_mail()

        task.add_done_callback(release)

    def _wake(self) -> None:
        self._news += 1
        if self._mail_event is None:
            self._mail_event = asyncio.Event()
        self._mail_event.set()

    def _mail_waiter(self) -> asyncio.Event:
        if self._mail_event is None:
            self._mail_event = asyncio.Event()
        return self._mail_event

    def _team_waiter(self) -> asyncio.Event:
        if self._team_waiting is None:
            self._team_waiting = asyncio.Event()
        return self._team_waiting

    def _holding(self) -> bool:
        """In `wait_for_messages` with nobody it's waiting on still working
        -- no one it asked who hasn't answered, none of its own team's tasks:
        waiting for word from outside (its manager's go-ahead, say)."""
        if not self._in_mail_wait:
            return False
        for aid in self._awaiting:
            other = self.org.agents.get(aid)
            # Its own team only: its manager is busy too -- awaiting this
            # very agent -- and a worker that told it "waiting for GO" was
            # never reported.
            if (
                other is not None
                and self._is_ancestor_of(other)
                and other.status != "fired"
                and other._busy()
            ):
                return False
        return all(t.done() for t in self.task_assignments.values())

    def _waiting_for_mail(self, handles: dict[str, Any]) -> tuple[list[Agent], float]:
        """(The agents behind `handles`, if every one of them has been
        holding for a message (`_holding`) for _HOLD_SECONDS and one of
        those waits is new to this agent's await_results; else []. And how
        soon to look again.) Then waiting for their tasks waits for
        nothing: they're waiting for a message, likely this agent's go-ahead
        (a live run: a lead told its tester to hold for GO, then awaited
        the tester's task; both waited out the tester's 10 minutes). A
        short wait -- a worker polling -- isn't holding; each wait is
        reported once, so an await right after doesn't return again."""
        agents = [self.org.agents.get(self.task_targets.get(h, "")) for h in handles]
        team = [a for a in agents if a is not None]
        if len(team) != len(agents) or not all(a._in_mail_wait for a in team):
            return [], 0.0
        if not all(a._holding() for a in team):
            # Waiting on their own team: nothing wakes this agent when that
            # ends -- it looks again.
            return [], 2.0
        if all(self._mail_waits_reported.get(a.id) == a._mail_waits for a in team):
            return [], 0.0
        held = min(time.monotonic() - a._mail_wait_since for a in team)
        if held < _HOLD_SECONDS:
            return [], _HOLD_SECONDS - held
        for a in team:
            self._mail_waits_reported[a.id] = a._mail_waits
        return team, 0.0

    def _start_reply_run(self, entry: dict[str, Any]) -> None:
        """Wake an idle agent to answer a message: its `complete` report is
        mailed back as the reply (to the user: shown in the conversation)."""
        sender = self.org.agents.get(entry.get("from_id") or "")
        floor = " (it's the user's turn to speak)" if self.role_type == "ceo" else ""
        who = sender.name if sender else "the user"
        prompt = f"{self._mail_label(entry)}: {entry['text']}\n\n"
        if self._task_open():
            # (Not saved: after a restart, from its history.)
            self.current_task = (
                self.current_task or latest_instruction(self.messages) or ""
            )
            why, go_on = _TASK_OPEN[self.status], "asks you to go on with it"
            if self.status == "blocked":
                why += f": {_clip(self.blocker_reason, 300)}"
                go_on = f"gives you what you need for it, or {go_on}"
            prompt += (
                f"{who} is waiting for your answer. Your last task isn't finished "
                f'({why}). It is: "{_clip(self.current_task, 300)}". If the message '
                f"{go_on}, do it, and once all of it is finished call `complete` with "
                "`task_finished` true and your full report. If not, do only what the "
                "message asks (check your files or your team if you must), then call "
                "`complete` with a short answer and without `task_finished`: the task "
                "stays open. Either way your report is sent back to them as your reply."
            )
        else:
            prompt += (
                f"You're between assignments{floor} and {who} is waiting for your "
                "answer. Do only what the message asks (check your files or your team "
                "if you must), then call `complete`: your report is sent back to them "
                "as your reply. Keep it short."
            )

        replied = False

        def send_reply(text: str) -> None:
            nonlocal replied
            if replied:
                return
            replied = True
            if sender is None:
                self._emit("chat", role="agent", text=text)
                return
            self._emit(
                "mail", to_id=sender.id, to_name=sender.name, text=text, reply=True
            )
            sender.receive_mail(text, self, reply=True)

        async def answer() -> None:
            stopped = False
            try:
                self._answering_to = sender
                result = await self.run(prompt, answering=True)
                if result.kind == "blocked":
                    text = self._blocker_text(
                        result.reason, result.needs, result.partial_progress
                    )
                else:
                    text = result.report or result.error or "(no answer)"
                if result.finished_task and self.parent is not None:
                    text += self.parent._open_task_finished(self, result, sender)
                if result.follow_ups:
                    # Suggested while answering (a TOOL REQUEST, say): a reply
                    # run's result goes nowhere else.
                    text += "\n\nSuggested follow-ups:\n" + "\n".join(
                        f"- {f.get('what', '')}"
                        + (f" (who: {f['who']})" if f.get("who") else "")
                        + (f" -- {f['rationale']}" if f.get("rationale") else "")
                        for f in result.follow_ups
                    )
            except asyncio.CancelledError:
                # Fired (or the session is stopping): the sender still
                # hears back, then the cancellation goes on.
                stopped = True
                why = (
                    "they were fired"
                    if self.status == "fired"
                    else "their run was ended -- the session stopped, or the "
                    "turn that asked was over"
                )
                text = f"({self.name} was stopped before answering: {why})"
            except Exception as e:  # noqa: BLE001 -- the sender still hears back
                text = f"(couldn't answer: {type(e).__name__}: {e})"
            finally:
                self._answering_to = None
            send_reply(text)
            if stopped:
                raise asyncio.CancelledError

        task = asyncio.get_running_loop().create_task(
            answer(), name=f"reply-{self.name}"
        )
        self._own_run(task, answering=True, hops=entry.get("hops", 0))
        self.side_tasks.add(task)
        task.add_done_callback(self.side_tasks.discard)
        # Cancelled before its first step (a fire in the same batch, the
        # session stopping): answer() never ran, the sender still hears back.
        task.add_done_callback(
            lambda _t: send_reply(
                f"(stopped before answering: {self.name} is {self.status})"
            )
        )
        # The message is being read now (it's the run's prompt, not mail).
        if sender is None:
            self._emit("user_message", text=entry["text"], delivered=True)
        else:
            self._emit("mail_read", count=1)

    async def finish_answering(self, seconds: float) -> None:
        """Until this agent isn't in a reply run: one that takes longer is
        stopped (whom it was answering hears so)."""
        while (run := self._run_task) is not None and self._run_answering:
            await asyncio.wait([run], timeout=seconds)
            if not run.done():
                run.cancel()
                await asyncio.wait([run])
            await asyncio.sleep(0)  # (its release: _own_run)

    def _task_open(self) -> bool:
        """Whether its task ended before it was finished, and nobody has given
        it another since. (Not the CEO's: its session takes that up.)"""
        status = self._status_before_reply or self.status
        return status in _TASK_OPEN and self.role_type != "ceo"

    def _finishes_task(self, args: dict[str, Any]) -> bool:
        """Whether this `complete`, in a run to answer a message, ends the task
        that was cut off or blocked too. Only the agent knows: "how far did you
        get?" and "go on with it" both end in a `complete`. (It went back to
        interrupted, or blocked, after either: finished work was assigned again
        at the next resume.)"""
        return (
            self._run_answering
            and self._task_open()
            and bool(args.get("task_finished"))
        )

    def _open_task_finished(
        self, child: Agent, result: RunResult, asked: Agent | None
    ) -> str:
        """A task this agent gave `child`, cut off or blocked before, is finished
        after all: its handle has the result, and its deliverables wait for the
        review, as if it had ended that way. Returns what to add to the
        child's answer, if this agent is the one that `asked`; else it's told
        in a message of its own (which doesn't wake it: nothing is asked)."""
        handle = next(
            (h for h, a in reversed(self.task_targets.items()) if a == child.id), None
        )
        if handle is None or self.status == "fired":
            return ""
        self.task_assignments.pop(handle, None)
        self._read_results.pop(handle, None)  # (how it had ended)
        self._restored_results[handle] = result.to_tool_payload()
        self._items_changed(self.deliverables.finished_after_all(handle))
        if asked is self:
            return f"\n\n(That finishes {handle} after all: `review` it.)"
        text = (
            f"I've finished {handle} after all, with a message from "
            f"{asked.name if asked else 'the user'}. `await_results` it for my report, "
            "then `review` it."
        )
        child._emit("mail", to_id=self.id, to_name=self.name, text=text, reply=True)
        self.receive_mail(text, child, reply=True)
        return ""

    def _only_answering_refusal(self) -> str | None:
        """An error for what ends the CEO's turn for the user, in a run that
        only answers a manager: the user has its last question or report, and
        their next message starts the next turn."""
        if self.role_type != "ceo" or not self._run_answering:
            return None
        return (
            "[error] You're only answering a message now; the user's next message "
            "starts your next turn. `complete` with your answer to the sender. If "
            "the user should know something before that, `reply_to_user`."
        )

    def _reply_work_refusal(self, args: dict[str, Any] | None = None) -> str | None:
        """An error for a reply run's `complete` while work it assigned is
        still running: a reply run doesn't wait for its team, so that work's
        outcome was never reported -- the sender was told "I've put W on it"
        and heard no more. Once per reply run: called again, it goes. (Not when
        that ends its task too: see _running_work_refusal.)"""
        if not self._run_answering or self._finishes_task(args or {}):
            return None
        run = asyncio.current_task()
        if run is not None and run is self._reply_work_refused_in:
            return None
        running = sorted(
            h
            for h in self._reply_assigned
            if (t := self.task_assignments.get(h)) is not None and not t.done()
        )
        if not running:
            return None
        self._reply_work_refused_in = run
        return (
            f"[error] You assigned {', '.join(running)} while answering, and it's still "
            "running: `await_results` it, so your answer can say how it went. (Or "
            "`complete` again to answer now -- the work goes on, and its result "
            "waits for your next assignment.)"
        )

    def _running_work_refusal(self, args: dict[str, Any] | None = None) -> str | None:
        """An error for a `complete` while tasks it assigned are still
        running: finishing ends them where they are (see
        `_drain_pending_assignments`), and nobody was told -- its manager got
        a plain "done". Once per run: called again, it goes. (An answer to a
        message stops nothing, unless it ends its task too.)"""
        if self._run_answering and not self._finishes_task(args or {}):
            return None
        run = asyncio.current_task()
        if run is not None and run is self._work_refused_in:
            return None
        going_on = self._work_going_on()
        if going_on is None:
            return None
        self._work_refused_in = run
        return (
            f"[error] {going_on} (If you don't need that work any more, call "
            "`complete` again: that stops it.)"
        )

    def _work_going_on(self) -> str | None:
        """What ending its task now would stop, or None."""
        running = [h for h, t in self.task_assignments.items() if not t.done()]
        if not running:
            return None
        named = []
        for h in running[:8]:
            who = self.org.agents.get(self.task_targets.get(h, ""))
            named.append(f"{h} ({who.name})" if who is not None else h)
        shown = ", ".join(named) + (" ..." if len(running) > 8 else "")
        return (
            f"Work you assigned is still going on: {shown}. Ending your task "
            "now stops it where it is, and what it had to say is lost. "
            "`await_results` those handles first, then `complete` with how they went."
        )

    def _placeholder_refusal(self, args: dict[str, Any]) -> str | None:
        """An error for a `complete` whose report says nothing -- a live
        run's two fired leads each completed with "placeholder" before their
        deliverable existed, and took their teams with them. Once per run:
        called again, it goes through. Not in a reply run (a short answer is
        an answer), unless it ends a task too."""
        if self._run_answering and not self._finishes_task(args):
            return None
        run = asyncio.current_task()
        if run is not None and run is self._placeholder_refused_in:
            return None
        report = args.get("report")
        text = _as_text(report).strip() if report is not None else ""
        # Placeholder text only: a terse "done" is a report (if a thin one).
        if text and not _PLACEHOLDER_REPORT.fullmatch(text):
            return None
        self._placeholder_refused_in = run
        return (
            f"[error] Your report is {text!r}: it's all your manager gets of this task. "
            "If the work isn't done yet, finish it first (a deliverable a worker's tool "
            "writes: `assign` it to a worker). Then `complete` with what you did, "
            "where it is and how you checked it."
        )

    async def _missing_files_refusal(self, args: dict[str, Any]) -> str | None:
        """An error for a `complete` whose report names workspace files that
        aren't there -- a live run's managers completed twice claiming files
        never written, caught only because someone listed the workspace.
        Paths with a folder in them (`src/game.js`, not "Three.js"), checked
        once per run: completing again goes through (a file named on purpose,
        "tests/old.py was removed")."""
        if self._run_answering and not self._finishes_task(args):
            return None
        if not self.workspace_dir:
            return None
        run = asyncio.current_task()
        if run is not None and run is self._missing_refused_in:
            return None
        report = _as_text(args.get("report") or "")
        claimed = _claimed_paths(report)
        if not claimed:
            return None
        base = Path(self.workspace_dir)
        scratch = Path(self.scratch_dir) if self.scratch_dir else None
        missing = await asyncio.to_thread(
            lambda: [c for c in claimed[:40] if not _in_workspace(base, c, scratch)]
        )
        if not missing:
            return None
        self._missing_refused_in = run
        shown = ", ".join(missing[:8]) + (" ..." if len(missing) > 8 else "")
        return (
            f"[error] Your report names workspace files that aren't there: {shown}. "
            "Check with `list_workspace` / `file_info`: if a deliverable is missing, "
            "finish it (or say so in the report); if it's in your scratch, "
            "`copy_to_workspace` it. If you name it on purpose (removed, planned), "
            "call `complete` again as it is."
        )

    async def _release_refusal(self) -> str | None:
        """An error for the CEO's `complete` while the workspace has files
        but release/ has none: what the user downloads is release/. Once per
        run; a task with no files (an answer, a report) completes as it is."""
        if self._run_answering or self.role_type != "ceo" or not self.workspace_dir:
            return None
        run = asyncio.current_task()
        if run is not None and run is self._release_refused_in:
            return None
        base = Path(self.workspace_dir)

        def work_without_release() -> bool:
            if release_files(base):
                return False
            # (Not the project's README.md: TaskGenie writes that itself.)
            return any(
                not p.name.endswith((".tg-edit-tmp", ".tg-tmp"))
                and p.relative_to(base).as_posix() != "README.md"
                for p in walk_files(base, skip_dirs=_UNLISTED_DIRS)
            )

        if not await asyncio.to_thread(work_without_release):
            return None
        self._release_refused_in = run
        return (
            "[error] The workspace has files but `release/` has none, and release/ is "
            "what the user takes away. Have a manager or worker put the finished "
            "deliverables there (copy_to_workspace / write_workspace into `release/`: "
            "not drafts, scratch, notes or reviews), then `complete`. If nothing "
            "here is meant as a download, call `complete` again as it is."
        )

    def _unread_mail_refusal(self, tool: str) -> str | None:
        """An error for ending the turn (`complete`, `stand_by`,
        `report_blocker`) while mail that came during it is unread: mail is
        read at the next turn, and there wouldn't be one -- the sender was
        told they'd read it, and waited for an answer that never came. Once
        per new piece of mail."""
        fresh = [
            e for e in self._mail_now() if e.get("seq", 0) > self._mail_refused_seq
        ]
        if not fresh:
            return None
        self._mail_refused_seq = max(e.get("seq", 0) for e in fresh)
        senders = sorted({str(e.get("from_name") or "the user") for e in fresh})
        return (
            f"[error] New messages arrived while you worked (from {', '.join(senders)}): "
            f"they're shown next. Read them (and answer if they ask), then call "
            f"`{tool}` again."
        )

    def _unanswered_refusal(self, tool: str) -> str | None:
        """An error for `stand_by` / `complete` while someone this agent
        messaged is still working on an answer: ending the turn stops them,
        and the answer is lost. Said once per set of such agents -- calling
        again ends the turn anyway (someone may never answer)."""
        pending = []
        for aid in list(self._awaiting):
            other = self.org.agents.get(aid)
            # An answer can still come only while they're running: one that
            # stopped (fired, or done without answering) isn't awaited any
            # more -- left in, it would refuse a turn's end long after.
            if (
                other is None
                or other.status == "fired"
                or not (other._busy() or other.side_tasks)
            ):
                self._awaiting.pop(aid, None)
                continue
            # Ending the turn stops only this agent's own team: a manager or
            # a peer it told something goes on (a worker's FYI to its lead
            # -- busy awaiting that very worker -- was refused).
            if self._is_ancestor_of(other):
                pending.append(other)
        ids = frozenset(a.id for a in pending)
        if not ids:
            self._warned_unanswered = frozenset()  # next time warns again
            return None
        if ids == self._warned_unanswered:
            return None
        self._warned_unanswered = ids
        names = ", ".join(a.name for a in pending)
        relay = (
            " and pass it on with `reply_to_user`" if self.role_type == "ceo" else ""
        )
        return (
            f"[error] {names} {'is' if len(pending) == 1 else 'are'} still working on "
            f"an answer to your message. Ending your turn now stops them and the "
            f"answer is lost. Call `wait_for_messages` to get it{relay}, then "
            f"`{tool}` again. (Calling `{tool}` again right away ends the turn anyway.)"
        )

    def _mail_label(self, entry: dict[str, Any]) -> str:
        """How a piece of mail introduces itself in the history."""
        sender_id = entry.get("from_id")
        if not sender_id:
            return "[Message from the user, who is supervising this run]"
        sender = self.org.agents.get(sender_id)
        name = entry.get("from_name") or sender_id
        if self.parent is not None and sender_id == self.parent.id:
            who = f"{name}, your manager"
        elif any(c.id == sender_id for c in self.children):
            who = f"{name}, your direct report"
        elif sender is not None and self._is_ancestor_of(sender):
            who = f"{name}, in your team"
        elif sender is not None and sender.role_type == "manager":
            who = f"{name}, a lead in another team"
        else:
            who = name
        kind = "Reply from" if entry.get("reply") else "Message from"
        return f"[{kind} {who} (id {sender_id})]"

    def _mail_now(self) -> list[dict[str, Any]]:
        """The mail this run is to read: all of it -- but the CEO, answering a
        manager, leaves what the user typed, which starts its next turn."""
        if self.role_type == "ceo" and self._run_answering:
            return [m for m in self.inbox if m.get("from_id") or m.get("notice")]
        return list(self.inbox)

    def _deliver_mail(self) -> None:
        """Turn the mailbox into one `user` message (start of a turn)."""
        if self._mail_event is not None:
            self._mail_event.clear()
        pending = self._mail_now()
        if not pending:
            return
        self.inbox = [m for m in self.inbox if m not in pending]
        if self._run_answering:
            # Someone nearer to real work asks too: what it does now is as
            # much for them.
            asked = [m.get("hops", 0) for m in pending if self._wakes(m)]
            self._mail_hops = min([self._mail_hops, *asked])
        self.messages.append(
            {
                "role": "user",
                "content": "\n\n".join(
                    f"{self._mail_label(m)}: {m['text']}" for m in pending
                ),
            }
        )
        from_user = [m["text"] for m in pending if not m.get("from_id")]
        if from_user:
            self._emit("user_message", text="\n\n".join(from_user), delivered=True)
        if len(from_user) < len(pending):
            self._emit("mail_read", count=len(pending) - len(from_user))

    def _is_ancestor_of(self, other: Agent) -> bool:
        node = other.parent
        while node is not None:
            if node is self:
                return True
            node = node.parent
        return False

    def _resolve_recipient(self, to: str) -> Agent | str:
        """Someone this agent may message: anyone below it, its manager, and
        -- for a lead -- any other manager in the company (leads talk to each
        other directly: the CEO had become everyone's relay)."""
        key = (to or "").strip()
        if key.lower() in ("manager", "parent", "boss"):
            if self.parent is None:
                return "you have no manager; to talk to the user, use `reply_to_user`"
            return self.parent
        target = self.org.agents.get(key)
        if target is None:
            named = [
                a for a in self.org.agents.values() if a.name == key and a is not self
            ]
            target = named[0] if len(named) == 1 else None
        if target is None:
            return (
                f"no agent with id {key!r} (use the id from `check_status` or `hire`)"
            )
        if target is self:
            return "that's you"
        peer = self.role_type != "worker" and target.role_type == "manager"
        if target is not self.parent and not self._is_ancestor_of(target) and not peer:
            if self.role_type == "worker":
                return (
                    f"{target.name} isn't in your team: you can message anyone below "
                    "you and your own manager (ask your manager to reach other teams)"
                )
            return (
                f"you can't message {target.name}: leads message anyone below them, "
                "their own manager and any other lead (`directory`); the CEO is "
                "reached through your own chain"
            )
        if target.status == "fired":
            return f"{target.name} was fired"
        return target

    async def _tool_message(self, to: str, text: str) -> str:
        target = self._resolve_recipient(_as_text(to))
        if isinstance(target, str):
            return f"[error] {target}"
        text = _as_text(text).strip()
        if not text:
            return "[error] the message is empty"
        if len(text) > MAX_MESSAGE_CHARS:
            return (
                f"[error] messages are limited to {MAX_MESSAGE_CHARS:,} characters "
                f"(this one is {len(text):,}): put the long part in a workspace file "
                "and send its path"
            )
        *then, sent = self._talk.get(target.id, (0, 0, 0))
        if then != [self._acts, target._acts]:
            sent = 0
        if sent >= _MAX_TALK:
            return (
                f"[error] Not sent: your last {sent} messages to {target.name} came "
                "with no work by either of you in between. Leave it at that: go on "
                "with your work, or end your task. (Something still to be done? Do "
                "it or `assign` it; after that you can message them again.)"
            )
        self._talk[target.id] = (self._acts, target._acts, sent + 1)
        self._emit("mail", to_id=target.id, to_name=target.name, text=text)
        was = target.status
        how = target.receive_mail(text, self)
        if how == "parked":
            # (Told to wait for an answer, agents waited, and sent it again.)
            return (
                f"Left for {target.name} ({was}), who isn't woken for it: they're "
                "between assignments, and this is the last of a chain of messages, "
                "each sent to answer the one before: those end here. They'll read it "
                "when they next run. Don't send it again or wait for an answer: say "
                f"in your report what you needed from {target.name}."
            )
        self._awaiting[target.id] = time.time()
        # A new message: its answer is worth a warning of its own.
        self._warned_unanswered = self._warned_unanswered - {target.id}
        when = (
            "they were idle and have been woken to answer it"
            if how == "woken"
            else "they'll read it at their next step"
        )
        return (
            f"Sent to {target.name} ({was}); {when}. Their answer will arrive as a "
            "message: `await_results` and `wait_for_messages` wake for it."
        )

    async def _tool_wait_for_messages(self, seconds: int = 120) -> str:
        if self._mail_now():
            return "You have new messages; they're shown next."
        limit = max(1, min(int(seconds or 120), 900))
        self.waiting_on = ["(messages)"]
        self._mail_waits += 1
        self._in_mail_wait = True
        self._mail_wait_since = time.monotonic()
        self._pause_jobs()  # (begun by a reply that came in after the pause)
        if self.parent is not None:
            # (Its manager may be awaiting this agent's task: it can't finish
            # while it waits for mail -- see _tool_await_results.)
            self.parent._team_waiter().set()
        try:
            await asyncio.wait_for(self._mail_waiter().wait(), timeout=limit)
        except TimeoutError:
            return f"No messages arrived in {limit}s."
        finally:
            self.waiting_on = []
            self._in_mail_wait = False
        return "New messages arrived; they're shown next."

    def _tool_directory(self, query: str = "") -> str:
        """Every other lead (manager): name, id, what it owns, whom it
        reports to, its status. Optionally only those matching `query`."""
        needle = str(query or "").strip().lower()
        rows = []
        for a in list(self.org.agents.values()):
            if a.role_type != "manager" or a.status == "fired" or a is self:
                continue
            owns = _charter_line(a)
            if needle and needle not in f"{a.name} {owns}".lower():
                continue
            boss = a.parent.name if a.parent is not None else "-"
            rows.append(
                f"- {a.name} (id {a.id}): {owns} -- reports to {boss}; {a.status}"
            )
        if not rows:
            return "No other leads" + (f" match {query!r}." if needle else " yet.")
        return (
            f"{len(rows)} lead(s). `message` any of them directly. (The CEO is "
            "reached through your own chain.)\n" + "\n".join(rows)
        )

    def _tool_reply_to_user(self, text: str) -> str:
        if self.role_type != "ceo":
            return (
                "[error] only the CEO talks to the user: `message` your manager instead"
            )
        text = _as_text(text).strip()
        if not text:
            return "[error] the reply is empty"
        self._emit("chat", role="ceo", text=text)
        return "Sent to the user."

    def _tool_name_session(self, name: str) -> str:
        if self.role_type != "ceo":
            return "[error] only the CEO names the session"
        if self.org.on_name is None:
            return "This run has no session to name. Go on."
        return self.org.on_name(_as_text(name))

    def _tool_deliverables(
        self,
        add: list[str] | None = None,
        change: list[dict[str, Any]] | None = None,
    ) -> str:
        mine = self.deliverables
        if not add and not change:
            if not mine:
                return "Your list is empty: `add` what you have to deliver."
            return mine.text()
        changed: dict[str, Item] = {}
        refused: list[str] = []
        for row in change or []:
            name = _as_text(row.get("id") or "")
            item = mine.find(name)
            if item is None:
                refused.append(f"no item {name!r} on your list")
                continue
            to, title = row.get("to"), _as_text(row.get("title") or "")
            try:
                if title:
                    mine.reword(item, title)
                    changed[item.id] = item
                if to == "done":
                    mine.accept(item)
                elif to == "drop":
                    mine.drop(item, _as_text(row.get("reason") or ""))
                elif to == "reopen":
                    mine.reopen(item)
                elif to or not title:
                    raise ValueError(
                        f"say what changes about {item.id}: `to` reopen, drop or done, "
                        "or a new `title` (in progress and blocked follow its tasks)"
                    )
                changed[item.id] = item
            except ValueError as e:
                refused.append(str(e))
        for title in add or []:
            try:
                item = mine.add(_as_text(title), self._works_on)
                changed[item.id] = item
            except ValueError as e:
                refused.append(str(e))
        self._items_changed(changed.values())
        no = "; ".join(refused)
        if not changed:
            return f"[error] Your list is as it was: {no}."
        return mine.text(changed.values()) + (f"\nNot changed: {no}." if no else "")

    def _items_named(self, names: list[str]) -> list[Item] | str:
        """The items of its list `assign` names, or what's wrong with them."""
        found: dict[str, Item] = {}
        for name in names:
            item = self.deliverables.find(_as_text(name))
            if item is None:
                there = [
                    f"{i.id} {i.title}"
                    for i in self.deliverables.items.values()
                    if i.state != "dropped"
                ]
                return (
                    f"no item {name!r} on your `deliverables` list, so nothing was "
                    "assigned. "
                    + (
                        f"It has: {'; '.join(there[-30:])}. `add` it"
                        if there
                        else "It's empty: `add` it"
                    )
                    + " first, or leave `deliverables` out."
                )
            found[item.id] = item
        return list(found.values())

    def _tool_check_status(
        self, agent_ids: list[str] | None = None, depth: int = 2
    ) -> str:
        depth = max(1, min(int(depth or 2), 4))
        if agent_ids:
            roots: list[Agent] = []
            for aid in agent_ids:
                target = self.org.agents.get(aid)
                if target is None or not self._is_ancestor_of(target):
                    return f"[error] {aid} isn't in your team"
                roots.append(target)
        else:
            roots = list(self.children)
        if not roots:
            return "You have no team yet: `hire` someone first."
        scheduler = getattr(LLM, "scheduler", None)  # absent on test doubles
        waiting_list = scheduler.snapshot().get("queue", []) if scheduler else []
        queue = {
            q["agent_id"]: (i + 1, q["lane"])
            for i, q in enumerate(waiting_list)
            if q.get("agent_id")
        }
        queue_len = len(waiting_list)
        generating = set(LIVE.active())
        now = time.time()
        lines: list[str] = []
        shown_depth = depth

        def describe(agent: Agent, level: int) -> None:
            pad = "  " * (level - 1)
            bits = [
                f"{pad}- {agent.name} ({agent.role_type}, id {agent.id}): {agent.status}"
            ]
            if agent.status in ("working", "blocked", "idle", "done", "interrupted"):
                bits[0] += f" for {_ago(now - agent.status_since)}"
            if agent.current_task:
                bits.append(f'task: "{_clip(agent.current_task, 140)}"')
            waiting = [
                self.org.agents[w].name
                for w in agent.waiting_on
                if w in self.org.agents
            ]
            if waiting:
                bits.append("waiting on " + ", ".join(waiting))
            elif "(messages)" in agent.waiting_on:
                bits.append("waiting for a message")
            elif agent.id in queue:
                pos, _lane = queue[agent.id]
                bits.append(f"waiting for a model slot (#{pos} of {queue_len})")
            elif agent.id in generating:
                bits.append("thinking right now")
            if agent.last_tool is not None:
                tool, ts, args = agent.last_tool
                bits.append(f"last tool {tool}({args}) {_ago(now - ts)} ago")
            if agent.last_said:
                bits.append(f'last said: "{_clip(agent.last_said, 160)}"')
            if agent.status == "blocked" and agent.blocker_reason:
                bits.append(f"blocked: {_clip(agent.blocker_reason, 120)}")
            if agent.deliverables:
                done, total = agent.deliverables.counts()
                bits.append(f"its own deliverables: {done} of {total} done")
            if agent.inbox:
                bits.append(f"{len(agent.inbox)} unread message(s)")
            if agent.children and level >= shown_depth:
                counts: dict[str, int] = {}
                for member in _subtree(agent)[1:]:
                    counts[member.status] = counts.get(member.status, 0) + 1
                bits.append(
                    "team: "
                    + ", ".join(f"{n} {st}" for st, n in sorted(counts.items()))
                )
            lines.append("; ".join(bits))
            if level < shown_depth:
                for child in agent.children:
                    describe(child, level + 1)

        # A big org at full depth is a report nobody can fit in context:
        # show fewer levels (each collapsed team as counts) until it fits.
        while True:
            lines.clear()
            for root in roots:
                describe(root, 1)
            if shown_depth == 1 or sum(len(x) + 1 for x in lines) <= _STATUS_MAX_CHARS:
                break
            shown_depth -= 1
        note = ""
        if shown_depth < depth:
            note = (
                f"(Showing {shown_depth} level(s) instead of {depth} to keep this "
                "short; pass `agent_ids` to look inside a team.)\n"
            )
        if sum(len(x) + 1 for x in lines) > _STATUS_MAX_CHARS:
            kept: list[str] = []
            size = 0
            for line in lines:
                size += len(line) + 1
                if size > _STATUS_MAX_CHARS:
                    break
                kept.append(line)
            note += (
                f"(Showing {len(kept)} of {len(lines)} members; pass `agent_ids` "
                "to see the rest.)\n"
            )
            lines[:] = kept
        totals: dict[str, int] = {}
        for root in roots:
            for member in _subtree(root):
                totals[member.status] = totals.get(member.status, 0) + 1
        summary = ", ".join(f"{n} {st}" for st, n in sorted(totals.items()))
        if self.deliverables:
            done, total = self.deliverables.counts()
            note = f"Your deliverables: {done} of {total} done.\n" + note
        return (
            f"Status at {time.strftime('%H:%M:%S')} -- {sum(totals.values())} in "
            f"scope: {summary}.\n" + note + "\n".join(lines)
        )

    def pause(self) -> None:
        """Hold this agent at its next turn boundary, or now if its model
        call is still waiting. An agent blocked in `await_results` keeps
        waiting for its team first; its subordinates are not paused."""
        if self.paused:
            return
        self.paused = True
        self.hold_now()
        self._emit("control", action="pause")

    def resume(self) -> None:
        if not self.paused:
            return
        self.paused = False
        if self._resume_event is not None:
            self._resume_event.set()
        self._emit("control", action="resume")

    def _holding_here(self) -> bool:
        return self.paused or self.org.holding

    async def _checkpoint(self) -> None:
        """The turn boundary: hold here while this agent, or its whole
        session, is paused (the turn it was in has finished: its reply, its
        tool calls), then deliver the mail that came meanwhile."""
        # A call without a reply makes the server refuse every request from
        # here on (400). Whatever ended a turn early should have answered its
        # calls (_seal_tool_batch): this one didn't, and it's a bug.
        if missed := seal_unanswered_tool_calls(self.messages):
            logger.error("%s: %d tool call(s) left unanswered", self.name, missed)
        await self._hold()
        self._deliver_mail()

    async def _hold(self) -> None:
        """Wait here while it's paused, or its session is."""
        if self._holding_here():
            # Background jobs don't survive a pause (job_status says so).
            jobs.stop_agent(self.id, jobs.PAUSE_REASON)
        while self._holding_here():
            if self._resume_event is None:
                self._resume_event = asyncio.Event()
            self._resume_event.clear()
            if not self._holding_here():  # resumed between the check and the clear
                break
            self._held, since = True, time.perf_counter()
            try:
                await self._resume_event.wait()
            finally:
                self._held = False
                self._held_seconds += time.perf_counter() - since

    def release_hold(self) -> None:
        """Its session's pause has ended: go on, unless it's paused itself."""
        if self._resume_event is not None:
            self._resume_event.set()

    def settled(self) -> bool:
        """Nothing a session's pause must wait for: holding (at a turn
        boundary, or before its model call went out), waiting on others (await_results / wait_for_messages --
        it holds when the wait ends), or not running at all."""
        if self._held or self.waiting_on:
            return True
        return not self._busy() and all(t.done() for t in self.side_tasks)

    def fire_by_user(self, reason: str) -> str:
        """Fire this agent on the user's behalf, through its parent (the
        same path as a manager firing it), and tell the parent why."""
        parent = self.parent
        if parent is None:
            raise ValueError("the CEO can't be fired")
        if self.status == "fired":
            return f"{self.name} is already fired."
        why = reason.strip() or "no reason given"
        result = parent._tool_fire(self.id, f"fired by the user: {why}")
        self._emit("control", action="fire", reason=why)
        parent.post_notice(
            f"I fired your subordinate {self.name} (id {self.id}). Reason: {why}. "
            "Any task handle you hold for them now reports status 'cancelled'; "
            "hire a replacement if their work is still needed."
        )
        return result

    def _model_override(self) -> str | None:
        """Return the role-based model override for this agent, or None."""
        if self.role_type == "ceo" and CONFIG.ceo_model:
            return CONFIG.ceo_model
        if self.role_type == "manager" and CONFIG.manager_model:
            return CONFIG.manager_model
        if self.role_type == "worker" and CONFIG.worker_model:
            return CONFIG.worker_model
        return None

    async def _run_loop(self, waits: list[dict[str, Any]] | None = None) -> RunResult:
        empty_turn_count = 0
        silences = 0  # see _MAX_SILENT
        # Turns that only waited on the team (await_results /
        # wait_for_messages that blocked, and brought something: mail, a
        # finished task) don't count toward TASKGENIE_MAX_TURNS: a lead's
        # turn at scale is mostly waiting, and the CEO's one long turn is the
        # whole job. A wait that brought nothing counts (a loop of
        # one-second waits went on for good).
        _turn = -1
        counted = 0
        waiting_turn = False
        tools_started = 0.0
        news_then = 0
        # The last reply was cut off at the output limit (see _maybe_compact).
        cut_off_last = False
        if waits:
            # Resumed in place (resume_paused): back in the waits it was in.
            waiting_turn = True
            tools_started = time.monotonic()
            news_then = self._news
            await self._finish_waits(waits)
        while True:
            waited = (
                waiting_turn
                and time.monotonic() - tools_started >= 1.0
                and self._news != news_then
            )
            waiting_turn = False
            if not waited:
                if counted >= CONFIG.max_turns_per_agent:
                    break
                counted += 1
            _turn += 1
            # Turn boundary: hold here while paused from the web UI, then
            # deliver any messages the user queued for this agent.
            await self._checkpoint()
            self._tell_date()
            self._tell_tools()

            # Pre-call compaction: if we're approaching the context
            # window, summarise older messages via the Archivist BEFORE
            # the API call, so we don't blow the limit and so we burn
            # fewer prompt tokens on this turn. (After a reply cut off at the
            # output limit, a long history is compacted sooner: a fresh
            # start before it tries again.)
            await self._maybe_compact(after_cut_off=cut_off_last)
            cut_off_last = False

            try:
                response = await self._call_llm()
            except Exception as e:  # noqa: BLE001 -- any LLM failure becomes an error result (or a compaction retry)
                # Reactive recovery: if the API said we exceeded the
                # context window, force a compaction and retry ONCE. The
                # heuristic in count_tokens occasionally under-counts a
                # heavy tool_result so this path catches the long tail.
                if _is_context_length_error(e):
                    logger.warning(
                        f"Agent {self.name} context length error, attempting recovery"
                    )
                    self._emit(
                        "error",
                        message=(
                            f"context window exceeded; compacting and retrying: {e}"
                        ),
                    )
                    compacted = await self._maybe_compact(force=True)
                    if compacted:
                        try:
                            response = await self._call_llm()
                        except Exception as e2:  # noqa: BLE001 -- any LLM failure after compaction becomes an error result
                            self._set_status("error", error=str(e2))
                            self._emit(
                                "error",
                                message=f"LLM call failed after compaction: {e2}",
                            )
                            return self._result(
                                kind="error",
                                error=f"{self.name} LLM failure: {e2}",
                            )
                    else:
                        self._set_status("error", error=str(e))
                        self._emit(
                            "error",
                            message=(
                                f"LLM call failed (compaction couldn't help): {e}"
                            ),
                        )
                        return self._result(
                            kind="error",
                            error=f"{self.name} LLM failure: {e}",
                        )
                else:
                    logger.error(f"Agent {self.name} LLM failure: {e}")
                    self._set_status("error", error=str(e))
                    self._emit("error", message=f"LLM call failed: {e}")
                    return self._result(
                        kind="error", error=f"{self.name} LLM failure: {e}"
                    )

            usage = response.get("usage") or {}
            # Anchor the real prompt size to the history length that was
            # sent (the assistant reply isn't appended yet).
            reported_prompt = int(usage.get("prompt_tokens", 0) or 0)
            self._usage_anchor = (
                (len(self.messages), reported_prompt) if reported_prompt else None
            )
            self._emit(
                "llm_call",
                prompt_tokens=usage.get("prompt_tokens", 0),
                completion_tokens=usage.get("completion_tokens", 0),
                duration_ms=response.get("duration_ms", 0.0),
                queued_ms=response.get("queued_ms", 0.0),
                answer_ms=response.get("answer_ms"),
                finish_reason=response.get("finish_reason"),
                reasoning=response.get("reasoning", "") or "",
                cached_tokens=usage.get("cached_tokens", 0),
            )

            # Accumulate per-agent token usage (cumulative across run() calls).
            self._count_usage(usage)

            # Check session token budget (if configured)
            if CONFIG.max_session_tokens > 0:
                # Every agent's tokens in this session. Prompt tokens the
                # server read from its cache aren't spent again: with long
                # histories most of a turn's prompt is.
                total = self.org.retired_tokens + sum(
                    a.spent_tokens() for a in self.org.agents.values()
                )
                if total > CONFIG.max_session_tokens:
                    err = (
                        f"Session token budget of {CONFIG.max_session_tokens} tokens "
                        f"exceeded (used {total})"
                    )
                    self._set_status("error", error=err)
                    self._emit("error", message=err)
                    return self._result(kind="error", error=err)

            content = whole_text(response.get("content", "") or "")
            tool_calls = response.get("tool_calls", []) or []
            waiting_turn = bool(tool_calls) and all(
                tc.get("name") in _WAIT_TOOLS for tc in tool_calls
            )
            tools_started = time.monotonic()
            news_then = self._news
            reasoning = whole_text(response.get("reasoning", "") or "")
            if response.get("finish_reason") == "length":
                # Thinking that ran to the output limit is usually a loop:
                # resent whole with every turn, it would fill the context
                # (and survive compaction among the recent messages).
                reasoning = _clip_runaway(reasoning)
            self.messages.append(
                self._build_assistant_message(
                    content,
                    tool_calls,
                    reasoning=reasoning,
                    reasoning_key=response.get("reasoning_key"),
                )
            )

            if content.strip():
                self.last_said = content.strip()
                self._emit("narrate", text=content.strip())

            if not tool_calls:
                empty_turn_count += 1
                cut_off = response.get("finish_reason") == "length"
                said = content.strip()
                if empty_turn_count >= 2 and (
                    unfinished := self._unread_mail_refusal("complete")
                    or self._unanswered_refusal("complete")
                    or (
                        self._running_work_refusal()
                        if said
                        # (Nothing to take as its report: told until it says
                        # something. A CEO that twice only thought "I'm
                        # waiting for them" ended the whole company's work.)
                        else self._work_going_on()
                        if silences < _MAX_SILENT and not self._run_answering
                        else None
                    )
                    or self._reply_work_refusal()
                ):
                    # Taken as its end below, that would end its task over
                    # mail it hasn't read or work still going on, as a
                    # `complete` would: told the same.
                    self._add_note(
                        (UNFINISHED_PREFIX if said else SILENT_PREFIX)
                        + unfinished.removeprefix("[error] ")
                    )
                    silences += not said
                    empty_turn_count = 0
                    cut_off_last = cut_off
                    continue
                if empty_turn_count >= 2 and said:
                    # It's answering in prose instead of calling `complete`:
                    # take that as its report.
                    self._set_status("done", report=content)
                    self._emit("complete", report=content, reply=self._run_answering)
                    return self._result(
                        kind="done",
                        report=content,
                        follow_ups=self._take_follow_ups(),
                    )
                if empty_turn_count >= 2:
                    # Nothing at all, twice: not a success its manager
                    # should build on.
                    why = (
                        "its replies were cut off at the output limit"
                        if cut_off
                        else "it replied with neither text nor a tool call"
                    )
                    err = f"{self.name} produced no answer: {why}"
                    self._set_status("error", error=err)
                    self._emit("error", message=err)
                    return self._result(kind="error", error=err)
                self._add_note(CUT_OFF_NUDGE if cut_off else NO_TOOL_CALL_NUDGE)
                cut_off_last = cut_off
                continue
            empty_turn_count = silences = 0

            for i, tc in enumerate(tool_calls):
                name = tc["name"]
                try:
                    args = _load_arguments(tc["arguments"])
                except (ValueError, TypeError) as e:  # JSONDecodeError is a ValueError
                    # (The stored call already holds {}: _build_assistant_message.)
                    if (
                        response.get("finish_reason") == "length"
                        and tc is tool_calls[-1]
                    ):
                        err = _cut_off_call(name)
                    else:
                        err = (
                            f"[tool_args_error] Invalid arguments for {name}: {e}. "
                            f"You sent: {_clip(str(tc['arguments']), 300)} -- call it "
                            "again with a JSON object."
                        )
                    self.messages.append(
                        {"role": "tool", "tool_call_id": tc["id"], "content": err}
                    )
                    self._emit("error", message=err)
                    continue
                if name == "complete" and args.get("report") is None and content:
                    # (The report written as the reply's text: that's fine.)
                    args = {**args, "report": content}
                # Not one of its tools: said so first. (Its arguments were
                # checked against the tool's schema first: a manager calling
                # a worker's write_workspace was told "missing `content`",
                # tried again, and gave up with a "placeholder" report.)
                args, problem = (
                    _fit_args(name, args) if self._has_tool(name) else (args, None)
                )
                if problem is not None:
                    err = (
                        f"[tool_args_error] {name}: {problem}. Call it again with "
                        "arguments of the types its schema gives."
                    )
                    self.messages.append(
                        {"role": "tool", "tool_call_id": tc["id"], "content": err}
                    )
                    self._emit("error", message=err)
                    continue

                self._emit("tool_call", tool=name, args=args)
                self.last_tool = (name, time.time(), _short_args(args))

                if name in ("stand_by", "ask_user", "report_blocker") and (
                    refusal := self._only_answering_refusal()
                ):
                    self.messages.append(
                        {"role": "tool", "tool_call_id": tc["id"], "content": refusal}
                    )
                    continue
                if name in ("stand_by", "complete", "report_blocker") and (
                    refusal := self._unread_mail_refusal(name)
                    or (name != "report_blocker" and self._unanswered_refusal(name))
                    or (name == "complete" and self._placeholder_refusal(args))
                    or (name == "complete" and self._running_work_refusal(args))
                    or (name == "complete" and self._reply_work_refusal(args))
                ):
                    self.messages.append(
                        {"role": "tool", "tool_call_id": tc["id"], "content": refusal}
                    )
                    continue
                if name == "complete" and (
                    refusal := await self._missing_files_refusal(args)
                    or await self._release_refusal()
                ):
                    self.messages.append(
                        {"role": "tool", "tool_call_id": tc["id"], "content": refusal}
                    )
                    continue

                if name == "stand_by" and self.role_type == "ceo":
                    still = [
                        h for h, t in self.task_assignments.items() if not t.done()
                    ]
                    if still:
                        self.messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc["id"],
                                "content": (
                                    f"[error] {len(still)} task(s) still running "
                                    f"({', '.join(still)}): `await_results` them "
                                    "first, then `complete` or `stand_by`."
                                ),
                            }
                        )
                        continue
                    note = str(args.get("note", "") or "")
                    self._set_status("idle")
                    self._seal_tool_batch(tool_calls, i, "Standing by for the user.")
                    return self._result(
                        kind="standby", report=note, follow_ups=self._take_follow_ups()
                    )

                if name == "complete":
                    report = _as_text(args.get("report", content or ""))
                    if finished := self._finishes_task(args):
                        self._status_before_reply = "done"  # (what it goes back to)
                        self.blocker_reason = self.blocker_needs = ""
                    answer_only = self._run_answering and not finished
                    self._set_status("done", report=report)
                    self._emit("complete", report=report, reply=answer_only)
                    self._seal_tool_batch(tool_calls, i, "Completed.")
                    return self._result(
                        kind="done",
                        report=report,
                        follow_ups=self._take_follow_ups(),
                        finished_task=finished,
                    )

                if name == "report_blocker":
                    reason = _as_text(args.get("reason", ""))
                    needs = _as_text(args.get("needs", ""))
                    partial = _as_text(args.get("partial_progress", ""))
                    self.blocker_reason = reason
                    self.blocker_needs = needs
                    self._set_status("blocked", reason=reason, needs=needs)
                    self._emit(
                        "blocked",
                        reason=reason,
                        needs=needs,
                        partial_progress=partial,
                    )
                    self._mail_blocker_to_parent(reason, needs, partial)
                    self._seal_tool_batch(tool_calls, i, "Blocker reported to parent.")
                    return self._result(
                        kind="blocked",
                        reason=reason,
                        needs=needs,
                        partial_progress=partial,
                        follow_ups=self._take_follow_ups(),
                    )

                if name == "ask_user" and self.role_type == "ceo":
                    question = _as_text(args.get("question", ""))
                    raw_options = args.get("options", []) or []
                    if not isinstance(raw_options, list):
                        raw_options = [raw_options]
                    options = [_as_text(o) for o in raw_options]
                    qctx = _as_text(args.get("context", ""))
                    self._set_status("blocked", question=question)
                    self._emit(
                        "question",
                        question=question,
                        options=options,
                        context=qctx,
                    )
                    self._seal_tool_batch(tool_calls, i, "Awaiting user response.")
                    return self._result(
                        kind="question",
                        question=question,
                        options=list(options),
                        context=qctx,
                        follow_ups=self._take_follow_ups(),
                    )

                if name == "suggest_follow_up":
                    entry = {
                        "what": _as_text(args.get("what_is_needed", "")),
                        "rationale": _as_text(args.get("rationale", "")),
                        "who": _as_text(args.get("who_should_do_it", "")),
                    }
                    self.follow_ups.append(entry)
                    self._emit("follow_up_suggested", **entry)
                    self.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc["id"],
                            "content": (
                                f"Follow-up recorded: {entry['what']}. "
                                "It will be passed to your parent when you complete. "
                                "Keep working on your assigned task."
                            ),
                        }
                    )
                    continue

                # Wrap the whole tool-execute + post-process pipeline in
                # one try. If ANYTHING here raises (dispatcher, json.dumps
                # on a weird return, dump_large_tool_result hitting disk
                # full, _emit failing on a BUS subscriber) we still emit
                # a `tool` reply for this tool_call_id and seal any
                # trailing tool_calls in the batch -- otherwise the next
                # API call 400s with a dangling tool_call_id.
                try:
                    try:
                        result = await self._execute_tool(name, args)
                    except asyncio.CancelledError:
                        # Stopped mid-tool (Ctrl+C, fired, parent finished
                        # without awaiting us). Seal this call and the rest
                        # of the batch BEFORE propagating, so the saved
                        # history has no dangling tool_call_id and a later
                        # re-assign / resume doesn't 400. CancelledError is
                        # a BaseException, so the pipeline `except
                        # Exception` below doesn't intercept it.
                        self._seal_tool_batch(
                            tool_calls,
                            i,
                            _interrupted_tool_note(name),
                            rest_content=(
                                "[skipped: the run was stopped before this "
                                "tool call ran]"
                            ),
                        )
                        raise
                    except Exception as e:  # noqa: BLE001 -- any tool failure is reported to the agent as [tool_error]
                        result = f"[tool_error] {type(e).__name__}: {e}"
                        self._emit("error", message=str(result))

                    await self._store_tool_result(tc["id"], name, args, result, _turn)
                except Exception as e:  # noqa: BLE001 -- whatever failed, the tool_call_id must get a reply
                    err = f"[tool_pipeline_error] {type(e).__name__}: {e}"
                    last = self.messages[-1] if self.messages else {}
                    already_appended = (
                        last.get("role") == "tool"
                        and last.get("tool_call_id") == tc["id"]
                    )
                    if not already_appended:
                        self.messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc["id"],
                                "content": err,
                            }
                        )
                    for j in range(i + 1, len(tool_calls)):
                        skip_tc = tool_calls[j]
                        self.messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": skip_tc["id"],
                                "content": (
                                    f"[skipped: agent halted on pipeline "
                                    f"error in `{name}`]"
                                ),
                            }
                        )
                    self._emit("error", message=err)
                    self._set_status("error", error=err)
                    return self._result(
                        kind="error",
                        error=f"{self.name} tool pipeline failure: {e}",
                    )

        self._set_status("exhausted")
        return self._result(
            kind="exhausted",
            error=f"{self.name} exhausted turn limit of {CONFIG.max_turns_per_agent}",
        )

    async def _store_tool_result(
        self, call_id: str, name: str, args: dict[str, Any], result: Any, turn: int
    ) -> None:
        """A tool's result into the history as its call's reply (a big one
        dumped to scratch, with a pointer), and on the bus."""
        picture = None
        if isinstance(result, ImageReply):
            # A picture (view_image, an MCP tool): in the reply's own content,
            # so the model sees it as the call's result. Only its text goes on
            # the bus (never the picture), and to scratch if it's long.
            picture, result = result.url, result.text
        result_str = (
            result
            if isinstance(result, str)
            # As written: escaped non-ASCII text costs tokens and is harder
            # for the model to read.
            else json.dumps(result, ensure_ascii=False, default=str)
        )
        # (One listing with a file in it whose name isn't UTF-8 -- an unzipped
        # old archive -- and no request of this agent's could be sent again.)
        result_str = whole_text(result_str)
        self._note_file_written(name, args, result_str)
        # If the result is bigger than the dump threshold, or than the room
        # left in the window (after this turn's earlier results), persist it to
        # scratch and replace the in-memory message with a pointer. Stops a
        # single fat read_workspace/exec_code output from dominating the
        # context window. The full text remains retrievable via read_file.
        # In a thread when it writes files: a big result is split into many,
        # which would stall the session's loop.
        limit = min(
            tool_output_limit_bytes(),
            tool_result_room(self.messages, self.tools, self._known_prompt_tokens()),
        )
        dump_args = (result_str, self.scratch_dir, turn, call_id, name, limit)
        if len(result_str) > limit:
            stored_content, dumped_paths = await asyncio.to_thread(
                dump_large_tool_result, *dump_args, part_bytes=dumped_part_bytes()
            )
        else:
            stored_content, dumped_paths = dump_large_tool_result(*dump_args)
        self.messages.append(
            {
                "role": "tool",
                "tool_call_id": call_id,
                "content": stored_content
                if picture is None
                else ImageReply(stored_content, picture).content(),
            }
        )
        if dumped_paths:
            self._emit(
                "tool_result",
                tool=name,
                result=stored_content,
                dumped_paths=dumped_paths,
                original_bytes=len(result_str),
            )
        else:
            self._emit("tool_result", tool=name, result=result_str)

    def _seal_tool_batch(
        self,
        tool_calls: list[dict[str, Any]],
        finishing_index: int,
        finishing_content: str,
        rest_content: str | None = None,
    ) -> None:
        """Append tool-result stubs for every unanswered tool_call_id when
        the run loop is about to return early on `complete` / `report_blocker`
        / `ask_user`. The matching assistant turn has already declared all
        these IDs in its `tool_calls`; if we don't seal them, the next time
        these messages hit the API (e.g., a follow-up turn) the API will
        400 because a tool_call has no matching tool reply.
        """
        if not (0 <= finishing_index < len(tool_calls)):
            raise ValueError(
                f"_seal_tool_batch finishing_index {finishing_index} out of "
                f"range for tool_calls of length {len(tool_calls)}"
            )
        finishing_name = tool_calls[finishing_index]["name"]
        for i in range(finishing_index, len(tool_calls)):
            tc = tool_calls[i]
            if i == finishing_index:
                content = finishing_content
            elif rest_content is not None:
                content = rest_content
            else:
                content = f"[skipped: agent returned after `{finishing_name}` in the same turn]"
            self.messages.append(
                {"role": "tool", "tool_call_id": tc["id"], "content": content}
            )

    def _note_file_written(self, tool: str, args: dict[str, Any], result: str) -> None:
        spec = _WRITE_TOOLS.get(tool)
        if spec is None or result.startswith(("ERROR", "[")):
            return
        where, key = spec
        path = args.get(key)
        if isinstance(path, str) and path:
            shared = where == "workspace"
            rel = _norm_rel(path, self.workspace_dir if shared else self.scratch_dir)
            self.files_touched[rel] = where
            if shared:
                self._run_files.add(rel)

    def _build_assistant_message(
        self,
        content: str,
        tool_calls: list[dict[str, Any]],
        *,
        reasoning: str = "",
        reasoning_key: str | None = None,
    ) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": "assistant", "content": content}
        # The model's thinking goes back with the turn, under the field the
        # server sent it in: chat templates that keep earlier turns'
        # thinking then render the history exactly as it was generated
        # (the model sees its reasoning, and a conversation cache matches).
        if reasoning and CONFIG.resend_reasoning:
            msg[reasoning_key or "reasoning_content"] = reasoning
        if tool_calls:
            msg["tool_calls"] = [
                {
                    "id": tc["id"],
                    "type": "function",
                    # Always a JSON object: servers parse every stored call's
                    # arguments into a dict for the chat template on each
                    # request, so one broken string (even in a call that's
                    # never run -- after `complete`, or a cancel) would fail
                    # all of this agent's later requests.
                    "function": {
                        "name": tc["name"],
                        "arguments": _object_arguments(tc["arguments"]),
                    },
                }
                for tc in tool_calls
            ]
        return msg

    def _has_tool(self, name: str) -> bool:
        return any(t["function"]["name"] == name for t in self.tools)

    async def _execute_tool(self, name: str, args: dict[str, Any]) -> Any:
        # Only the tools this agent was given: a model can name any tool,
        # and every registered tool has a dispatcher.
        own = {t["function"]["name"] for t in self.tools}
        if name not in own:
            hint = ""
            if self.role_type != "worker" and REGISTRY.is_work_tool(name):
                # A worker's tool (writing files, running code): a lead
                # gets it done by a worker.
                hint = (
                    f" It's a worker's tool: `assign` the work to a worker on your "
                    f"team (or `hire` one) and have them use {name}."
                )
            return (
                f"[unknown_tool] {name} is not one of your tools.{hint} "
                f"Yours: {', '.join(sorted(own))}."
            )
        if name not in _TALK_TOOLS:
            self._acts += 1
        if REGISTRY.dispatcher(name) is None:
            # Called below with its arguments as keywords: one the schema
            # doesn't have (a `message` with `task_handles: []`) was a
            # TypeError, and the message never went. Ignored, as the other
            # tools' dispatchers ignore it.
            props = (
                ((REGISTRY.get(name) or {}).get("function") or {}).get("parameters")
                or {}
            ).get("properties") or {}
            args = {k: v for k, v in args.items() if k in props}
        if name == "hire":
            return self._tool_hire(**args)
        if name == "assign":
            return self._tool_assign(**args)
        if name == "await_results":
            return await self._tool_await_results(**args)
        if name == "review":
            return self._tool_review(**args)
        if name == "rehire":
            return self._tool_rehire(**args)
        if name == "fire":
            return self._tool_fire(**args)
        if name == "deliverables":
            return self._tool_deliverables(**args)
        if name == "check_status":
            return self._tool_check_status(**args)
        if name == "message":
            return await self._tool_message(**args)
        if name == "wait_for_messages":
            return await self._tool_wait_for_messages(**args)
        if name == "reply_to_user":
            return self._tool_reply_to_user(**args)
        if name == "name_session":
            return self._tool_name_session(**args)
        if name == "directory":
            return self._tool_directory(**args)
        dispatcher = REGISTRY.dispatcher(name)
        if dispatcher is not None:
            return await dispatcher(self, args)
        return f"[unknown_tool] {name}"

    def _tool_hire(self, name: str, role_type: str, role_prompt: str) -> dict[str, Any]:
        if self.role_type == "worker":
            return {"error": "workers cannot hire others"}
        if role_type not in ("manager", "worker"):
            return {"error": f"invalid role_type {role_type!r}"}
        # Nobody is hired below depth max_depth, and a manager on that
        # deepest level could hire no one: there, only workers.
        if self.depth + 1 > CONFIG.max_depth:
            return {
                "error": (
                    f"max hierarchy depth ({CONFIG.max_depth}) reached: you can't "
                    "hire. Do the work with the team you have, or `report_blocker`."
                )
            }
        if role_type == "worker" and self.role_type == "ceo" and CONFIG.max_depth > 1:
            # (Its prompt says so too: a worker of its own has no lead to
            # check its work, and the CEO doesn't know the code.)
            return {
                "error": (
                    "you hire managers only, never workers: a manager hires the "
                    "workers for its area and checks their work. Hire a manager for "
                    "this (role_type 'manager'), or `assign` it to one you have."
                )
            }
        if role_type == "manager" and self.depth + 1 >= CONFIG.max_depth:
            return {
                "error": (
                    f"max hierarchy depth ({CONFIG.max_depth}) reached: a manager "
                    "this deep couldn't hire anyone. Hire a worker instead."
                )
            }

        if CONFIG.max_agents > 0:
            # (Fired agents don't count: they cost nothing any more.)
            active = sum(1 for a in self.org.agents.values() if a.status != "fired")
            if active >= CONFIG.max_agents:
                return {
                    "error": (
                        f"the session's agent limit ({CONFIG.max_agents}, "
                        "TASKGENIE_MAX_AGENTS) is reached: no more hires. Give the "
                        "work to someone you have (`assign`), or `fire` someone "
                        "who's finished to make room."
                    )
                }

        if role_type == "manager":
            full_prompt = manager_prompt(name, self.name, role_prompt)
        else:
            full_prompt = worker_prompt(name, self.name, role_prompt)

        child = Agent(
            name=name,
            role_type=role_type,  # type: ignore[arg-type]
            system_prompt=full_prompt,
            parent=self,
            depth=self.depth + 1,
        )
        self.children.append(child)
        self._emit(
            "hire",
            child_id=child.id,
            child_name=name,
            role_type=role_type,
            role_prompt=role_prompt,
        )
        return {"agent_id": child.id, "name": name, "role_type": role_type}

    def _tool_assign(
        self, agent_id: str, task: str, deliverables: list[str] | None = None
    ) -> dict[str, Any]:
        child = self._lookup_child(agent_id)
        if isinstance(child, str):
            return {"error": child}
        items = self._items_named(deliverables or [])
        if isinstance(items, str):
            return {"error": items}
        if child.status == "fired":
            return {"error": f"{child.name} was fired and cannot be assigned tasks"}
        if child._in_reply_run:
            return {
                "error": (
                    f"{child.name} is answering a message right now. Try again in a "
                    "moment (if the message was yours, `wait_for_messages` wakes "
                    "you when they answer)."
                )
            }
        if child._busy():
            # Which task, and whose: "already running" read as "idle but
            # stuck" to leads whose worker was simply still busy.
            mine = next(
                (
                    h
                    for h, t in self.task_assignments.items()
                    if not t.done() and self.task_targets.get(h) == child.id
                ),
                None,
            )
            how = (
                f"your task {mine} is still running: `await_results` it first (or "
                "`message` them to change course)"
                if mine
                else "on a task someone else gave them: `message` them, or assign "
                "the work to someone free"
            )
            return {"error": f"{child.name} is still working, {how}."}

        task_handle = f"task-{uuid.uuid4().hex[:6]}"
        coro_task = asyncio.create_task(child.run(task), name=task_handle)
        child._own_run(coro_task)
        coro_task.add_done_callback(self._child_finished)
        self.task_assignments[task_handle] = coro_task
        if self._run_answering:
            self._reply_assigned.add(task_handle)
        self.task_targets[task_handle] = child.id
        self._emit(
            "assign",
            task_handle=task_handle,
            agent_id=agent_id,
            agent_name=child.name,
            task=task,
        )
        child._works_on = [self.id, items[0].id] if items else self._works_on
        self._items_changed(self.deliverables.assigned(items, task_handle, child.id))
        result: dict[str, Any] = {
            "task_handle": task_handle,
            "agent_id": agent_id,
            "agent_name": child.name,
        }
        if items:
            result["deliverables"] = [self.deliverables.line(i) for i in items]
        return result

    async def _tool_await_results(
        self, task_handles: list[str]
    ) -> dict[str, dict[str, Any]]:
        """Wait for the handles' results -- or for mail. A message (from the
        user, the manager or the team) ends the wait early: finished handles
        report as usual, the others as `still_running` (they keep going;
        the agent awaits them again after reading its mail)."""
        results: dict[str, dict[str, Any]] = {}
        live: dict[str, asyncio.Task[RunResult]] = {}
        for h in task_handles:
            t = self.task_assignments.get(h)
            if t is None:
                results[h] = self._result_for_missing_handle(h)
            else:
                live[h] = t
        mail = self._mail_waiter()
        team = self._team_waiter()
        waiting = {h: t for h, t in live.items() if not t.done()}
        holding: list[Agent] = []
        if waiting and not mail.is_set():
            mail_wait = asyncio.ensure_future(mail.wait())
            try:
                while waiting and not mail.is_set():
                    team.clear()  # (before the check: a wait begun after it wakes us)
                    holding, recheck = self._waiting_for_mail(waiting)
                    if holding:
                        break
                    self.waiting_on = [self.task_targets.get(h, h) for h in waiting]
                    team_wait = asyncio.ensure_future(team.wait())
                    # Raises CancelledError if WE are cancelled (Ctrl+C, our
                    # parent fired us): never swallowed. A cancelled child
                    # just completes its task and is reported below.
                    try:
                        await asyncio.wait(
                            {*waiting.values(), mail_wait, team_wait},
                            return_when=asyncio.FIRST_COMPLETED,
                            timeout=recheck or None,
                        )
                    finally:
                        team_wait.cancel()
                    waiting = {h: t for h, t in waiting.items() if not t.done()}
            finally:
                mail_wait.cancel()
                self.waiting_on = []
        for h, t in live.items():
            if h in self._restored_results:
                # Cut off or blocked before, and finished while this waited
                # (_open_task_finished).
                results[h] = self._restored_results[h]
                continue
            if not t.done():
                child = self.org.agents.get(self.task_targets.get(h, ""))
                results[h] = {
                    "status": "still_running",
                    "agent_id": child.id if child else None,
                    "agent_name": child.name if child else None,
                }
                if child is not None and child in holding:
                    results[h]["waiting_for_messages"] = True
                continue
            if t.cancelled():
                results[h] = {"status": "cancelled"}
            elif t.exception() is not None:
                exc = t.exception()
                results[h] = {
                    "status": "error",
                    "error": f"{type(exc).__name__}: {exc}",
                }
            else:
                r = t.result()
                results[h] = (
                    r.to_tool_payload()
                    if isinstance(r, RunResult)
                    else {"status": "done", "report": str(r)}
                )
            self._task_ended(h, t)  # (its callback may not have run yet)
        for h, payload in results.items():
            items = self.deliverables.of_task(h)
            if items and payload.get("status") != "still_running":
                results[h] = {
                    **payload,
                    "deliverables": [self.deliverables.line(i) for i in items],
                }
        reports = await self._save_reports(results)
        # Read only now that it's handed over: counted as read when the wait
        # began, a result was in no save any more, and gone if the process
        # ended before the wait did.
        for h, payload in results.items():
            ended = h in live or h in self._restored_results
            if ended and payload["status"] != "still_running":
                self._read_results[h] = {
                    "status": payload["status"],
                    "report": reports.get(h, ""),
                }
        if holding and not mail.is_set():
            names = ", ".join(a.name for a in holding)
            results["_note"] = {
                "status": "team_waiting",
                "message": (
                    f"{names} {'is' if len(holding) == 1 else 'are'} waiting for a "
                    "message (`wait_for_messages`) and won't finish until one "
                    "comes -- if it's your go-ahead they're waiting for (you told "
                    "them to hold), `message` them now. Then `await_results` "
                    "again with the handles still_running."
                ),
            }
        elif any(v.get("status") == "still_running" for v in results.values()):
            results["_note"] = {
                "status": "woken",
                "message": (
                    "A message arrived for you (shown next). Handles marked "
                    "still_running are still working: answer the message if it "
                    "needs an answer, then call `await_results` again with them."
                ),
            }
        return results

    async def _save_reports(self, results: dict[str, dict[str, Any]]) -> dict[str, str]:
        """Keep each finished report in this agent's scratch (reports/), and
        say where: after a compaction the handle -- and the report -- were
        gone from the history, and a lead had its worker write a long report
        again from scratch. Returns handle -> file."""
        todo = []
        for h, payload in results.items():
            if payload.get("status") != "done" or not payload.get("report"):
                continue
            child = self.org.agents.get(self.task_targets.get(h, ""))
            name = child.name if child else "agent"
            rel = f"reports/{h}-{re.sub(r'[^A-Za-z0-9_-]+', '_', name)[:40]}.md"
            files = payload.get("files_written") or []
            text = (
                f"# Report from {name} ({h})\n\n"
                + (f"Files written: {', '.join(files)}\n\n" if files else "")
                + str(payload["report"])
                + "\n"
            )
            todo.append((h, rel, text))
        if not todo or not self.scratch_dir:
            return {}
        from taskgenie.tools.work import _make_parents, _safe_path, _write_text_safe

        base = Path(self.scratch_dir)

        def write() -> dict[str, str]:
            done = {}
            for h, rel, text in todo:
                try:
                    p = _safe_path(str(base), rel)
                    _make_parents(p, base)
                    _write_text_safe(p, base, text, "overwrite")
                except (OSError, ValueError):
                    continue
                done[h] = rel
            return done

        saved = await asyncio.to_thread(write)
        for h, rel in saved.items():
            results[h]["report_saved"] = f"{rel} (in your scratch: `read_file`)"
        return saved

    def _result_for_missing_handle(self, handle: str) -> dict[str, Any]:
        """Payload for a handle with no live task in this process: a result
        saved before a restart, one that was read before it, or a handle whose
        task was lost when the session stopped (task objects don't survive a
        restart). The last gets an actionable message instead of a bare
        'unknown task_handle', since the parent's own history still
        references it."""
        restored = self._restored_results.get(handle)
        if restored is not None:
            return restored
        if read := self._read_results.get(handle):
            where = (
                {"report_saved": f"{read['report']} (in your scratch: `read_file`)"}
                if read["report"]
                else {}
            )
            return {
                "status": read["status"],
                **where,
                "message": (
                    "You were given this result already, before the session was "
                    "restarted. The task has ended: don't assign it again to see it."
                ),
            }
        target_id = self.task_targets.get(handle)
        if target_id is None:
            return {"status": "error", "error": "unknown task_handle"}
        child = self.org.agents.get(target_id)
        name = child.name if child else target_id
        status = child.status if child else "unknown"
        return {
            "status": "error",
            "error": (
                f"task_handle {handle} is no longer live: the session was "
                f"interrupted after it was assigned. {name} is now '{status}' "
                "with its history intact; `assign` it again to continue. (Unless you "
                "had its result before: reports are in your scratch, `reports/`.)"
            ),
        }

    def _tool_review(self, task_handle: str, accepted: bool, feedback: str) -> str:
        target_id = self.task_targets.get(task_handle)
        if target_id is None:
            given = ", ".join(
                f"{h} ({a.name})"
                for h, aid in list(self.task_targets.items())[-10:]
                if (a := self.org.agents.get(aid)) is not None
            )
            return (
                f"[error] Nothing was reviewed: you gave out no task {task_handle!r}. "
                "`review` takes the task_handle `assign` returned"
                + (f"; your latest: {given}." if given else ".")
            )
        self._emit(
            "review",
            task_handle=task_handle,
            target_id=target_id,
            accepted=accepted,
            feedback=feedback,
        )
        verdict = "ACCEPTED" if accepted else "REJECTED"
        changed = self.deliverables.reviewed(task_handle, accepted)
        self._items_changed(changed)
        said = f"Review {verdict} for {task_handle}. Feedback recorded."
        items = self.deliverables.of_task(task_handle)
        if items and not changed:
            said += " It's still running: review it again once it has finished."
        return "\n".join([said, *(f"- {self.deliverables.line(i)}" for i in items)])

    def _tool_rehire(self, agent_id: str, new_role_prompt: str) -> str:
        child = self._lookup_child(agent_id)
        if isinstance(child, str):
            return f"[error] {child}"
        # A live run reads and appends to `child.messages` every turn;
        # swapping the list underneath it would splice the old run's turns
        # into the new charter's history. Check the task too, not just the
        # status: a just-fired child is 'fired' but may still be unwinding.
        still_running = child._busy() or any(
            not t.done()
            for h, t in self.task_assignments.items()
            if self.task_targets.get(h) == child.id
        )
        if still_running:
            return (
                f"[error] {child.name} is still running a task; rehiring now "
                "would swap its history mid-run. Call `await_results` on its "
                "task_handle first, or `fire` it and hire a replacement."
            )
        if child.status == "fired":
            # (Fired by you or the user: back, it would also have got past
            # TASKGENIE_MAX_AGENTS, which doesn't count the fired.)
            return (
                f"[error] {child.name} was fired: `hire` someone new for the new "
                "charter instead."
            )
        if child.role_type == "manager":
            full_prompt = manager_prompt(child.name, self.name, new_role_prompt)
        else:
            full_prompt = worker_prompt(child.name, self.name, new_role_prompt)
        stopped = child._start_over(full_prompt)
        child._set_status("idle", reason="rehired")
        self._emit(
            "rehire",
            agent_id=agent_id,
            agent_name=child.name,
            new_role_prompt=new_role_prompt,
        )
        note = (
            f" {stopped} task(s) its team was still on under the old charter were "
            "stopped."
            if stopped
            else ""
        )
        return f"Rehired {child.name} with new charter.{note}"

    def _start_over(self, system_prompt: str) -> int:
        """A new charter and a new history, and with them everything that
        came from the old one. Returns how many of its team's tasks were
        still running and are stopped now."""
        self.system_prompt = system_prompt
        self.messages = [{"role": "system", "content": system_prompt}]
        # A stale compaction floor would suppress compaction until the new
        # history outgrew the old one. (And its back-off after failed
        # compactions: kept, a 1-message history waited for hundreds before
        # compacting again.)
        self._compaction_floor = 0
        self._compaction_failures = 0
        self._compaction_retry_at = 0
        self._told_date = today()
        self._told_tools = self._own_tools()
        self._usage_anchor = None
        # Files the old charter read or wrote: kept, the new one could
        # overwrite a version it has never seen, and its fact sheet named
        # files as its own work.
        self.workspace_stamps = {}
        self.files_touched = {}
        self._items_changed(self.deliverables.end(f"{self.name} got a new charter"))
        self._works_on = None
        self._unanswered = False
        # (What was assigned under it and still runs is stopped below.)
        self.task_assignments = {
            h: t for h, t in self.task_assignments.items() if not t.done()
        }
        self.task_targets = {h: self.task_targets[h] for h in self.task_assignments}
        self._restored_results = {}
        self._read_results = {}
        self.blocker_reason = self.blocker_needs = ""
        self.current_task = self.last_said = ""
        self.last_tool = None
        self._awaiting = {}
        self._warned_unanswered = frozenset()
        # A blocked manager's team works on (a pause doesn't drain): nobody
        # has those handles any more.
        running = [
            t
            for member in _subtree(self)
            for t in member.task_assignments.values()
            if not t.done()
        ]
        for t in running:
            t.cancel()
        return len(running)

    def _tool_fire(self, agent_id: str, reason: str) -> str:
        child = self._lookup_child(agent_id)
        if isinstance(child, str):
            return f"[error] {child}"
        # Use _set_status (not direct assignment) so subscribers see the
        # transition event -- the web UI relies on `state` events to
        # re-colour the node; without the event it appeared stuck in the
        # previous status until the next emit on that agent.
        #
        # Mark the whole subtree fired BEFORE cancelling anything: run()'s
        # cancellation handler keeps an existing 'fired' status instead of
        # overwriting it with 'interrupted'.
        child._set_status("fired", reason=reason)
        child._cancel_side_tasks()
        fired_below = child._fire_descendants(f"{child.name} was fired")
        for handle, t in list(self.task_assignments.items()):
            if self.task_targets.get(handle) == child.id and not t.done():
                t.cancel()
        self._emit("fire", agent_id=agent_id, agent_name=child.name, reason=reason)
        msg = f"Fired {child.name}. Reason: {reason}"
        if fired_below:
            msg += f" ({fired_below} subordinate(s) under them were fired too.)"
        return msg

    def _fire_descendants(self, reason: str) -> int:
        """Fire every agent below this one and cancel any of their tasks
        still running. Returns how many agents changed to 'fired'.

        Cancelling this agent's own run is not enough on its own: a manager
        that returned 'blocked' or 'question' leaves its children running
        (pauses don't drain), so those tasks have to be cancelled directly.
        """
        count = 0
        for sub in self.children:
            if sub.status != "fired":
                sub._set_status("fired", reason=reason)
                count += 1
            sub._cancel_side_tasks()
            count += sub._fire_descendants(reason)
        for t in self.task_assignments.values():
            if not t.done():
                t.cancel()
        return count

    def _lookup_child(self, agent_id: str) -> Agent | str:
        child = self.org.agents.get(agent_id)
        if not child:
            return f"no agent with id {agent_id}"
        if child not in self.children:
            return f"{agent_id} is not your direct subordinate"
        return child
