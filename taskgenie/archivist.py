"""Compaction: shrink an agent's message history when it's about to blow
the context window, or when a new task follows a long history of finished ones
(`Agent._long_history_before`).

Who writes the summary:

  - The agent itself, in its own conversation (the default). The request
    is exactly the agent's next request would be -- same system prompt,
    same tools, same history -- plus one instruction message at the end.
    A server that caches conversations has all of it already, so only the
    instruction is read: at 800k tokens of history that's the difference
    between ~0 s and ~50 s of prompt reading at 16k tok/s. It's the
    agent's own call, in its own lane of the model queue.
  - The Archivist (its own system prompt, a transcript of the middle
    band, no tools) when the agent's request no longer fits its context
    window -- the reactive path after a context-length error, or a
    compaction request that overflowed. Nothing it reads is cached.

Design choice: NOT a full Agent and NOT a bus event source. Pure async
function that takes a message list and returns a compacted one. The
calling Agent is responsible for emitting `compaction_start` /
`compaction_end` events around the call so the web UI can show the
compaction on the TARGET agent's activity log (rather than as a spurious
depth-99 tree node).

Lifecycle:

  1. Preserve verbatim: system prompt, original user task, the last
     `keep_recent` messages (snapped FORWARD to avoid starting the
     recent band with a `tool` message whose matching assistant turn
     would land in the about-to-be-summarised middle), and the most
     recent instruction (a later task assignment, user follow-up,
     answer, or unblock) if it would otherwise fall in the middle.
     (After an overflow, the biggest tool results among the recent
     messages may go to scratch: `_spill_recent`.)
  2. Ask for a summary (the agent, or the Archivist -- above). Length
     and format are the model's call (it's told the history's size and
     the window); the harness only rejects a summary that doesn't
     actually shrink the history (see `Agent._maybe_compact`).
  3. Save the replaced messages, whole, to files in the agent's scratch
     (`_save_history`): what the summary lacks can be looked up.
  4. Splice the summary, the harness's fact sheet (running task handles,
     the team, files written, those files -- facts the model can't lose) and the
     pinned instruction, if any, in between the original task and the
     recent band as a single `[archived summary]` user message.

If the LLM call fails or returns nothing useful, we return the original
messages unchanged. Caller is responsible for not retrying forever
(see `Agent._maybe_compact`'s `_compaction_floor` tracking).
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import re
from collections.abc import Awaitable, Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from taskgenie.config import CONFIG
from taskgenie.context import (
    INLINE_BYTES,
    count_tokens,
    dump_large_tool_result,
    dumped_part_bytes,
)
from taskgenie.images import part_text
from taskgenie.llm import LLM, WaitCallback, is_context_length_error
from taskgenie.prompts import (
    DATE_NOTE_PREFIX,
    HARNESS_NUDGES,
    MAIL_PREFIXES,
    NEVER_ANSWERED_NOTE,
    RESUMED_NOTE,
    SILENT_PREFIX,
    TOOLS_NOTE_PREFIX,
    UNFINISHED_PREFIX,
)

logger = logging.getLogger(__name__)

# Per-message cap used ONLY when the full transcript overflows the
# archivist's context window (see compact_messages).
FALLBACK_EXCERPT_CHARS = 2000

ARCHIVED_SUMMARY_PREFIX = "[archived summary"
PINNED_INSTRUCTION_MARKER = (
    "\n\n[most recent instruction, kept verbatim from earlier in this conversation]:\n"
)
FACTS_MARKER = "\n\n[fact sheet from the harness, as of this compaction]:\n"
# What the user and the agent's manager wrote to it mid-run (mail): their
# instructions ("use Postgres after all") must survive a compaction word for
# word, not only if the summary happens to keep them. Carried forward by
# later compactions; the newest are kept when there's too much.
STANDING_MARKER = "\n\n[messages from the user and your manager, kept word for word]:\n"
STANDING_MAX_CHARS = 12_000
# A mail message holds one or more "[Message from ...]: text" pieces.
_MAIL_PIECE_RE = re.compile(r"\n\n(?=\[(?:Message|Reply) from )")
_STANDING_SENDER_RE = re.compile(
    r"^\[(?:Message|Reply) from (?:the user\b|[^\]]*, your manager \()"
)
# Opens the instruction that asks an agent to summarise itself.
SELF_COMPACTION_MARKER = "[Context compaction]"

# The agent's own model call: its history (plus the instruction) in, the
# reply out. Sends the agent's tools so the request matches its cache.
InContextChat = Callable[[list[dict[str, Any]]], Awaitable[dict[str, Any]]]

# Makes a model call that says when it waits (`LLM.chat`'s on_wait).
InLine = Callable[
    [Callable[[WaitCallback | None], Awaitable[dict[str, Any]]]],
    Awaitable[dict[str, Any]],
]


async def _straight(
    call: Callable[[WaitCallback | None], Awaitable[dict[str, Any]]],
) -> dict[str, Any]:
    return await call(None)


ARCHIVIST_SYSTEM_PROMPT = (
    "You are an Archivist. An agent's context window is filling up, so you "
    "are replacing an older stretch of its message history with a summary. "
    "The agent continues from your summary plus its most recent messages. "
    "The originals are only in files it would have to look things up in.\n\n"
    "LENGTH AND FORMAT ARE YOUR CALL. There is no fixed limit. Write as much "
    "as the agent genuinely needs to carry on without redoing work or "
    "dropping commitments, and no more: a short exploratory stretch may need "
    "a few sentences, a long stretch full of decisions, findings and file "
    "changes may need several structured sections. Every line should earn "
    "its place -- the point is to free context.\n\n"
    "PRESERVE:\n"
    "  - What has been DELIVERED (done and checked) and what is still OPEN. "
    'Never label anything the agent\'s "current task": the instruction kept '
    "verbatim says that.\n"
    "  - Exact values VERBATIM: hashes, sizes, version and section numbers, gate "
    "thresholds, file:line anchors, task handles, agent ids, a reviewer's "
    "acceptance criteria. A paraphrased hash is worse than none.\n"
    "  - Every instruction the agent received from the user or its parent "
    "(task assignments, follow-ups, answers, unblock guidance), keeping "
    "their concrete constraints and choices intact.\n"
    "  - Key decisions made and WHY.\n"
    "  - Files created, modified, or read (mention paths).\n"
    "  - Blockers encountered and how they were resolved.\n"
    "  - Results of any code execution that matter for future decisions, "
    "INCLUDING which exec tool ran it (exec_code = scratch / private, "
    "exec_workspace = shared deliverables) -- the CWD changes what the "
    "result means for next steps.\n\n"
    "DROP:\n"
    "  - Verbatim narrations.\n"
    "  - Tool-call argument JSON.\n"
    "  - Long file contents (just note the path was read).\n"
    "  - Redundant exploration.\n\n"
    "Reply with ONLY the summary. No preamble."
)


class CompactionSkipped(Exception):
    """Raised by `compact_messages` when the history cannot be safely
    compacted (e.g. degenerate alternation that would slice past the
    original task, or a non-user message at the task index). The caller
    distinguishes this from transient LLM failures so the repeat-compact
    floor is only advanced for GENUINE no-ops, not for retryable blips.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class _Overflow(Exception):
    """The agent's own compaction request didn't fit its context window."""


class _NoSummary(Exception):
    """Asked twice, the agent answered with a tool call or nothing. A model
    that does it twice will likely keep doing it, so the Archivist writes
    the summary instead of the harness asking again every turn."""


class CompactionTransientFailure(Exception):
    """Raised by `compact_messages` when the Archivist's LLM call failed
    in a way that COULD succeed on retry (network, rate limit, empty
    content). Caller does NOT advance the floor for these so the next
    threshold cross retries.
    """

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


def _safe_recent_keep(messages: list[dict[str, Any]], keep_recent: int) -> int:
    """Snap `keep_recent` forward so messages[-keep_recent:] never STARTS
    with a `tool` message.

    Why: a `tool` reply only makes sense after the `assistant` turn whose
    `tool_calls` declared the matching `tool_call_id`. If the recent band
    begins with `tool` and the matching `assistant` is in the middle band
    (about to be summarised away), the next API call 400s on a dangling
    tool_call_id. Sliding forward (= keeping MORE messages) pulls the
    matching assistant into the recent band.
    """
    n = len(messages)
    if keep_recent <= 0 or keep_recent >= n:
        return keep_recent
    while keep_recent < n and messages[n - keep_recent].get("role") == "tool":
        keep_recent += 1
    return keep_recent


def is_instruction(msg: dict[str, Any]) -> bool:
    """True for `user` messages that carry an instruction for the agent:
    task assignments, USER FOLLOW-UP / ANSWER / UNBLOCK, /reset notices.

    Excludes the harness's own `user`-role filler: the no-tool-call nudge,
    the notes after a pause, on a new day and when its tools changed, and
    earlier archived summaries.
    """
    if msg.get("role") != "user":
        return False
    content = msg.get("content")
    if not isinstance(content, str):
        return False
    if content.startswith(ARCHIVED_SUMMARY_PREFIX):
        return False
    # Mail ("how's it going?") is conversation, not the task to keep.
    if content.startswith(
        (
            *MAIL_PREFIXES,
            UNFINISHED_PREFIX,
            SILENT_PREFIX,
            RESUMED_NOTE,
            NEVER_ANSWERED_NOTE,
            DATE_NOTE_PREFIX,
            TOOLS_NOTE_PREFIX,
        )
    ):
        return False
    return content not in HARNESS_NUDGES


def _latest_instruction(middle: list[dict[str, Any]]) -> str | None:
    """Text of the newest instruction in the about-to-be-summarised band.

    Walks newest-first. A real instruction message wins; failing that, an
    earlier archived summary may be carrying a pinned instruction from a
    previous compaction -- carry it forward, or the second compaction
    would summarise away what the first one preserved.
    """
    for msg in reversed(middle):
        if is_instruction(msg):
            return str(msg["content"])
        content = msg.get("content")
        if (
            msg.get("role") == "user"
            and isinstance(content, str)
            and content.startswith(ARCHIVED_SUMMARY_PREFIX)
            and PINNED_INSTRUCTION_MARKER in content
        ):
            return content.split(PINNED_INSTRUCTION_MARKER, 1)[1]
    return None


def _format_messages_for_summary(
    messages: list[dict[str, Any]], excerpt_chars: int | None = None
) -> str:
    """Render the middle band into a readable transcript for the Archivist.

    Messages are included in full by default. `excerpt_chars` cuts each to
    its first N characters; `compact_messages` uses that only as a fallback
    when the full transcript overflows the archivist's context window.
    (Tool outputs above `dump_tool_output_above_bytes` are already pointers
    to scratch files by the time they reach here.)
    """
    lines: list[str] = []
    for i, msg in enumerate(messages):
        role = msg.get("role", "?")
        content = msg.get("content", "") or ""
        if isinstance(content, list):
            # A picture is `[image]` here, never its data.
            content = " ".join(part_text(p) for p in content)
        excerpt = str(content)
        if excerpt_chars is not None:
            excerpt = excerpt[:excerpt_chars]
        tool_calls = msg.get("tool_calls", []) or []
        if tool_calls:
            names = ", ".join(
                tc.get("function", {}).get("name", "?") for tc in tool_calls
            )
            excerpt = f"{excerpt} [called: {names}]"
        lines.append(f"[{i}] {role}: {excerpt}")
    return "\n".join(lines)


@dataclass
class _Plan:
    """What a compaction keeps and what it replaces."""

    system_msg: dict[str, Any]
    original_task: dict[str, Any]
    first_real_idx: int
    middle: list[dict[str, Any]]
    recent: list[dict[str, Any]]
    pinned_text: str | None
    # Mail from the user / the agent's manager in `middle`, kept verbatim.
    standing: list[str] = field(default_factory=list)


def _plan(messages: list[dict[str, Any]], keep_recent: int) -> _Plan:
    """Split the history into kept parts and the band to summarise, or
    raise CompactionSkipped when it can't be compacted safely."""
    # Snap keep_recent forward if the slice would dangle a tool_call_id.
    adjusted_keep = _safe_recent_keep(messages, keep_recent)
    if len(messages) <= adjusted_keep + 2:
        # Snap consumed everything (or nearly everything). This is the
        # degenerate alternating-history case: the recent band swallowed
        # the would-be middle. Not a transient failure -- the history
        # structure itself prevents compaction.
        raise CompactionSkipped(
            f"recent band ({adjusted_keep} messages) too large vs total "
            f"({len(messages)}) to leave a meaningful middle"
        )

    system_msg = messages[0]
    # Find the first non-system message; that's the original task.
    first_real_idx = 1
    while (
        first_real_idx < len(messages)
        and messages[first_real_idx].get("role") == "system"
    ):
        first_real_idx += 1
    if first_real_idx >= len(messages):
        raise CompactionSkipped("no non-system messages in history")
    original_task = messages[first_real_idx]
    # The compacted output puts the original task at position 1. If that
    # message is an assistant turn WITH tool_calls, the matching tool
    # replies (now in the summarised middle) become dangling refs and
    # the next API call 400s. Bail in that specific case. Plain
    # assistant messages without tool_calls are fine (tests pre-populate
    # this shape; production always starts with role="user").
    if original_task.get("role") == "assistant" and (
        original_task.get("tool_calls") or []
    ):
        raise CompactionSkipped(
            f"original task at index {first_real_idx} is an assistant "
            "turn with tool_calls; compacting would orphan tool_call_ids"
        )

    middle = messages[first_real_idx + 1 : -adjusted_keep]
    recent = messages[-adjusted_keep:]
    if len(middle) < 2:
        raise CompactionSkipped(
            f"middle band only {len(middle)} message(s) -- not worth a round-trip"
        )

    # The most recent instruction is what the agent is working on NOW. If
    # it isn't already in the verbatim recent band, it would otherwise be
    # squeezed into the summary -- a CEO mid-follow-up could lose the
    # user's actual request. Pin it verbatim alongside the summary. (A
    # user message carries no tool_call_ids, so moving it is safe.)
    pinned_text = (
        None if any(is_instruction(m) for m in recent) else _latest_instruction(middle)
    )
    return _Plan(
        system_msg,
        original_task,
        first_real_idx,
        middle,
        recent,
        pinned_text,
        _standing_messages(middle),
    )


def _standing_messages(middle: list[dict[str, Any]]) -> list[str]:
    """The user's and the manager's mail in the band being summarised (and
    what an earlier compaction kept of theirs), oldest first, newest kept
    if there's more than STANDING_MAX_CHARS."""
    found: list[str] = []
    for msg in middle:
        content = msg.get("content")
        if msg.get("role") != "user" or not isinstance(content, str):
            continue
        if content.startswith(ARCHIVED_SUMMARY_PREFIX):
            if STANDING_MARKER in content:
                carried = content.split(STANDING_MARKER, 1)[1]
                carried = carried.split(PINNED_INSTRUCTION_MARKER, 1)[0]
                found.extend(p for p in _MAIL_PIECE_RE.split(carried) if p.strip())
            continue
        if not content.startswith(MAIL_PREFIXES):
            continue
        found.extend(
            piece
            for piece in _MAIL_PIECE_RE.split(content)
            if _STANDING_SENDER_RE.match(piece)
        )
    kept: list[str] = []
    total = 0
    for piece in reversed(found):
        total += len(piece) + 2
        if total > STANDING_MAX_CHARS and kept:
            break
        kept.append(piece[:STANDING_MAX_CHARS])
    return list(reversed(kept))


def _splice(plan: _Plan, summary: str, *, by: str, facts: str) -> list[dict[str, Any]]:
    """The compacted history: system prompt, original task, one summary
    message (summary, the harness's fact sheet, the user's and manager's
    messages, the pinned instruction -- in that order, so the pinned text
    stays last for the next compaction to carry forward), then the recent
    band verbatim."""
    author = "written by you" if by == "self" else "written by the Archivist"
    content = (
        f"{ARCHIVED_SUMMARY_PREFIX} of {len(plan.middle)} earlier messages, "
        f"{author}]: {summary}"
    )
    if facts:
        content += FACTS_MARKER + facts
    if plan.standing:
        content += STANDING_MARKER + "\n\n".join(plan.standing)
    if plan.pinned_text is not None:
        content += PINNED_INSTRUCTION_MARKER + plan.pinned_text
    summary_msg = {"role": "user", "content": content}
    return [plan.system_msg, plan.original_task, summary_msg, *plan.recent]


def _shown(raw: Any) -> str:
    """A call's arguments, for the index of a saved history: the first value
    that's text (a path, a command), short."""
    try:
        args = json.loads(raw) if isinstance(raw, str) else raw
    except ValueError:
        return ""
    values = args.values() if isinstance(args, dict) else ()
    text = next((" ".join(v.split()) for v in values if isinstance(v, str)), "")
    return text if len(text) <= 48 else text[:45] + "..."


def _whole(middle: list[dict[str, Any]]) -> Iterator[tuple[str, list[str]]]:
    """Each message as text, word for word (a picture is `[image]`), with the
    calls it made ("read_workspace src/a.py")."""
    names: dict[str, str] = {}
    for i, msg in enumerate(middle, start=1):
        content = msg.get("content") or ""
        if isinstance(content, list):
            content = " ".join(part_text(p) for p in content)
        role, made = str(msg.get("role", "?")), []
        if role == "tool":
            role = f"result of {names.get(str(msg.get('tool_call_id')), 'a tool')}"
        lines = [f"=== {i}. {role}", str(content)]
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            name, raw = str(fn.get("name", "?")), fn.get("arguments") or ""
            names[str(tc.get("id"))] = name
            lines.append(f"-> {name} {raw}")
            made.append(f"{name} {_shown(raw)}".strip())
        yield "\n".join(lines) + "\n\n", made


# The index of a saved history: as many of its files, and of the calls in each,
# are named in the fact sheet.
_INDEX_FILES = 12
_INDEX_CALLS = 8


def _save_history(middle: list[dict[str, Any]], folder: str, number: int) -> str:
    """The messages a compaction replaces, whole, in files in the agent's
    scratch (`history-<number>-<part>.log`; each small enough to read back
    whole). Returns the fact sheet's lines about them: what's in which."""
    # (Imported here: tools/work.py imports the agent's side.)
    from taskgenie.tools.work import _safe_path, _write_text_safe

    size = max(1024, dumped_part_bytes() * 3 // 4)
    parts: list[str] = [""]
    calls: list[list[str]] = [[]]
    for text, made in _whole(middle):
        if parts[-1] and len(parts[-1]) + len(text) > size:
            parts.append("")
            calls.append([])
        calls[-1] += made
        # (A message longer than a file goes on in the next.)
        while len(parts[-1]) + len(text) > size:
            room = size - len(parts[-1])
            parts[-1] += text[:room]
            text = text[room:]
            parts.append("")
            calls.append([])
        parts[-1] += text
    width = len(str(len(parts)))
    names = [
        f"history-{number:02d}-{i:0{width}d}.log" for i in range(1, len(parts) + 1)
    ]
    for name, part in zip(names, parts, strict=True):
        _write_text_safe(_safe_path(folder, name), Path(folder), part, "overwrite")
    intro = (
        f"- The {len(middle)} messages this replaces are in your scratch, word for "
        "word. `read_file` the one you need when the summary lacks an exact detail:"
    )
    lines = [intro]
    for name, made in list(zip(names, calls, strict=True))[:_INDEX_FILES]:
        seen = list(dict.fromkeys(made))
        more = len(seen) - _INDEX_CALLS
        shown = "; ".join(seen[:_INDEX_CALLS]) + (f"; {more} more" if more > 0 else "")
        lines.append(f"  - {name}: {shown or '(no tool calls)'}")
    if len(names) > _INDEX_FILES:
        lines.append(f"  - ... through {names[-1]}")
    if number > 1:
        lines.append(
            "  - Your earlier compactions' are there too: history-01-... to "
            f"history-{number - 1:02d}-..."
        )
    return "\n".join(lines)


def self_compaction_instruction(
    messages: list[dict[str, Any]],
    plan: _Plan,
    *,
    retry: bool = False,
    between_tasks: bool = False,
) -> str:
    """The message appended to the agent's own conversation to ask it for
    its summary. Never stored: only the summary is."""
    kept = ["your system prompt", "your original task"]
    if plan.pinned_text is not None:
        kept.append("the most recent instruction you were given")
    if plan.standing:
        kept.append("the messages the user and your manager sent you")
    kept.append(f"your last {len(plan.recent)} messages")
    why = (
        "You have a new task (above). Before you start on it, the harness replaces "
        f"your history of the work before it (about {count_tokens(plan.middle):,} "
        "tokens, which you'd otherwise read again at every step) with a summary that "
        "YOU write now: what you should still know of that work."
        if between_tasks
        else f"Your context is nearly full (about {count_tokens(messages):,} of "
        f"{CONFIG.ctx_window_tokens:,} tokens), so the harness is about to replace "
        "most of your history with a summary that YOU write now."
    )
    text = (
        f"{SELF_COMPACTION_MARKER} {why} Kept verbatim: "
        + ", ".join(kept)
        + f". Everything else -- {len(plan.middle)} messages -- is replaced by your "
        "summary. It stays in files in your scratch, to look an exact detail up in; "
        "but from now on you know only what the summary says.\n\n"
        "Write the summary now, as plain text. Do not call any tools. Length and "
        "format are your call: as much as you need to carry on without redoing work "
        "or dropping commitments, and no more.\n\n"
        "KEEP: what you have DELIVERED (done and checked) and what is still OPEN -- "
        'don\'t label anything your "current task": the instruction kept verbatim '
        "says what you were asked; every instruction from the user or your manager, with its concrete "
        "constraints, choices and acceptance criteria (a reviewer's too); key "
        "decisions and why; files you created, changed or read (paths, and file:line "
        "anchors you cite); what failed and what is still open -- be honest, a "
        "summary that hides a failure misleads you later; results of code you ran "
        "that matter, and whether it ran in your scratch dir (exec_code) or the "
        "workspace (exec_workspace).\n"
        "EXACT VALUES VERBATIM: hashes, sizes, version and section numbers, gate "
        'thresholds, task handles and agent ids -- a paraphrased hash or "section 7" '
        "is worse than none. An open checklist (item -> evidence -> pass/fail/to "
        "check) keeps you from re-running what already passed.\n"
        "DROP: narration, tool-call JSON, long file contents (note the path), dead "
        "ends that don't matter any more.\n\n"
        "The harness adds a fact sheet after your summary (your running task "
        "handles, your team, the files you wrote), so those don't need copying "
        "exactly."
    )
    if retry:
        text += (
            "\n\nYour last reply to this called a tool or was empty. Reply with the "
            "summary itself, as plain text, and call no tools."
        )
    return text


async def _summary_in_context(
    chat: InContextChat,
    messages: list[dict[str, Any]],
    plan: _Plan,
    between_tasks: bool = False,
) -> str:
    """Ask the agent to summarise itself, in its own conversation: the
    request is its history plus one instruction, so a server that caches
    conversations only reads the instruction. Raises `_Overflow` when the
    server says the request doesn't fit and `_NoSummary` when no summary
    came back (the caller falls back to the Archivist for both), and
    `CompactionTransientFailure` when the call itself failed."""
    for retry in (False, True):
        instruction = self_compaction_instruction(
            messages, plan, retry=retry, between_tasks=between_tasks
        )
        try:
            response = await chat([*messages, {"role": "user", "content": instruction}])
        except Exception as e:
            if is_context_length_error(e):
                raise _Overflow(str(e)) from e
            raise CompactionTransientFailure(
                f"the agent's compaction call raised: {type(e).__name__}: {e}"
            ) from e
        summary = (response.get("content") or "").strip()
        # (Cut off by the reply limit: half a summary would replace the
        # history -- the Archivist writes it instead.)
        if response.get("finish_reason") == "length":
            raise _NoSummary("the summary was cut off at the reply limit")
        if response.get("cut_short"):
            raise CompactionTransientFailure("the summary's stream was cut off")
        if summary and not response.get("tool_calls"):
            return summary
    raise _NoSummary("the agent called a tool or replied empty, twice")


def _discard(_delta: dict[str, Any]) -> None:
    pass


async def _summary_by_archivist(
    target_name: str,
    messages: list[dict[str, Any]],
    plan: _Plan,
    agent_id: str | None,
    calls: list[dict[str, Any]] | None = None,
    in_line: InLine = _straight,
) -> str:
    """The Archivist (its own prompt, no tools) summarises the middle band
    from a transcript. Reads the band afresh: nothing comes from a cache.
    Used when the agent's context no longer fits a request of its own."""
    middle = plan.middle
    header = (
        f"Summarize this stretch of history (messages "
        f"{plan.first_real_idx + 1}-{len(messages) - len(plan.recent) - 1} "
        f"of {len(messages)} for agent {target_name!r}). It is roughly "
        f"{count_tokens(middle):,} tokens; the agent's whole context window "
        f"is {CONFIG.ctx_window_tokens:,} tokens."
    )

    async def _summarize(transcript: str) -> dict[str, Any]:
        # The system lane: ahead of workers in the model queue (whoever is
        # being compacted can't continue until this returns), capped by
        # max_concurrent_system_llm. The caller holds no slot here:
        # _maybe_compact runs BEFORE the agent's own LLM.chat.
        response = await in_line(
            lambda on_wait: LLM.chat(
                messages=[
                    {"role": "system", "content": ARCHIVIST_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": f"{header}\n\n--- TRANSCRIPT ---\n{transcript}",
                    },
                ],
                tools=None,
                lane="system",
                agent_id=agent_id,
                label=f"Archivist for {target_name}",
                # Streamed (the pieces are dropped): the request timeout then
                # applies between pieces, not to a whole summary of a huge
                # history read cold.
                on_delta=_discard,
                # Its own cache: this prompt isn't the agent's.
                conversation=f"{agent_id}/archivist" if agent_id else "archivist",
                on_wait=on_wait,
            )
        )
        if calls is not None:
            calls.append(response)  # counted by the caller (stats, the budget)
        return response

    # First attempt: every message in full, so the archivist can keep what
    # matters from long messages (a child's report is often the most
    # valuable thing in a manager's history). It's only used once the
    # agent's own context overflowed, so the band may not fit the
    # archivist either: then fall back to excerpts.
    try:
        response = await _summarize(_format_messages_for_summary(middle))
    except Exception as e:
        if not is_context_length_error(e):
            raise CompactionTransientFailure(
                f"archivist LLM call raised: {type(e).__name__}: {e}"
            ) from e
        excerpted = (
            f"[Note: the full transcript didn't fit your context window, so "
            f"each message below is cut to its first {FALLBACK_EXCERPT_CHARS:,} "
            "characters.]\n"
            + _format_messages_for_summary(middle, excerpt_chars=FALLBACK_EXCERPT_CHARS)
        )
        try:
            response = await _summarize(excerpted)
        except Exception as e2:
            raise CompactionTransientFailure(
                "archivist LLM call raised even with per-message excerpts: "
                f"{type(e2).__name__}: {e2}"
            ) from e2

    summary = (response.get("content") or "").strip()
    if not summary:
        raise CompactionTransientFailure("archivist LLM returned empty content")
    if response.get("finish_reason") == "length":
        # Half a summary replacing the history loses the rest for good.
        raise CompactionTransientFailure("the Archivist's summary was cut off")
    if response.get("cut_short"):
        raise CompactionTransientFailure("the Archivist's stream was cut off")
    return summary


def _spill_recent(
    messages: list[dict[str, Any]], keep_recent: int, spill_dir: str
) -> list[dict[str, Any]] | None:
    """A copy of the history with the biggest tool results among its recent
    messages in files in `spill_dir` instead (as dump_large_tool_result does
    when a result arrives), until those messages take a third of the window
    at most. None if there was nothing to do.

    For an overflow: the recent messages are kept whole, so results that fill
    the window by themselves left an agent nothing to compact, for good."""
    start = max(1, len(messages) - _safe_recent_keep(messages, keep_recent))
    # (The history that was refused may be under the configured window: the
    # server's own can be smaller.)
    window = min(CONFIG.ctx_window_tokens, count_tokens(messages))
    names = {
        tc.get("id"): str(tc.get("function", {}).get("name", ""))
        for msg in messages[start:]
        for tc in msg.get("tool_calls") or []
    }
    big = [
        i
        for i in range(start, len(messages))
        if messages[i].get("role") == "tool"
        and isinstance(messages[i].get("content"), str)
        and len(messages[i]["content"]) > INLINE_BYTES
    ]
    out = list(messages)
    spilled = False
    for i in sorted(big, key=lambda i: -len(messages[i]["content"])):
        if count_tokens(out[start:]) <= window // 3:
            break
        content, call_id = messages[i]["content"], str(messages[i].get("tool_call_id"))
        # (Some servers' call ids start over each turn: a name of its own.)
        digest = hashlib.sha1(content.encode("utf-8", "replace")).hexdigest()[:8]
        pointer, _paths = dump_large_tool_result(
            content,
            spill_dir,
            i,
            f"{call_id}-{digest}",
            names.get(call_id, "tool"),
            INLINE_BYTES,
            part_bytes=dumped_part_bytes(window),
        )
        out[i] = {**messages[i], "content": pointer}
        spilled = True
    return out if spilled else None


async def compact_messages(
    target_name: str,
    messages: list[dict[str, Any]],
    keep_recent: int | None = None,
    *,
    agent_id: str | None = None,
    in_context: InContextChat | None = None,
    facts: str = "",
    outcome: dict[str, Any] | None = None,
    spill_dir: str | None = None,
    history_dir: str | None = None,
    number: int = 1,
    between_tasks: bool = False,
    in_line: InLine = _straight,
) -> list[dict[str, Any]]:
    """Return a compacted copy of `messages`.

    With `in_context` (the agent's own model call), the agent writes the
    summary itself, in its own conversation -- the default, see the module
    docstring. Without it, or when the agent's request no longer fits its
    context window, the Archivist writes it. `facts` (the harness's fact
    sheet) is appended to the summary either way; `outcome["by"]` says who
    wrote it ("self" / "archivist").

    Raises `CompactionSkipped` when the history can't be safely compacted
    (degenerate alternation, non-user original task, not enough middle).
    Raises `CompactionTransientFailure` when the model call failed in a
    way that could succeed on retry. Caller distinguishes these so the
    repeat-compact floor only advances for genuine skips.

    Does NOT publish bus events; the caller (Agent) emits
    `compaction_start` / `compaction_end` around the await so the web UI
    can route activity to the right target agent's display.

    `agent_id` only labels the Archivist's place in the model queue.

    `spill_dir` (after an overflow) lets the biggest of the recent tool
    results, otherwise kept whole, go to files there: see `_spill_recent`.
    With nothing older to summarise, or no summary to be had, that's the
    whole compaction (`outcome["by"]` is then "spill").

    `history_dir` is where the replaced messages are kept (the agent's
    `number`th compaction: `_save_history`). `between_tasks`: a new task is
    the reason, not a full window; the agent is told so. `in_line` makes the
    Archivist's call (`Agent._in_line`: held if the agent is paused).
    """
    if keep_recent is None:
        keep_recent = CONFIG.compact_keep_recent
    spilled = None
    if spill_dir is not None:
        spilled = await asyncio.to_thread(
            _spill_recent, messages, keep_recent, spill_dir
        )
        messages = spilled or messages
    try:
        plan = _plan(messages, keep_recent)
        by = "archivist"
        summary: str | None = None
        if in_context is not None:
            try:
                summary = await _summary_in_context(
                    in_context, messages, plan, between_tasks
                )
                by = "self"
            except (_Overflow, _NoSummary):
                # Too big for a request of its own, or it won't summarise:
                # the Archivist writes it.
                summary = None
        if summary is None:
            calls: list[dict[str, Any]] = []
            if outcome is not None:
                # The Archivist's calls, for the caller to count: they were in
                # no stats, token count or budget (and each reads up to a whole
                # window, uncached).
                outcome["archivist_calls"] = calls
            summary = await _summary_by_archivist(
                target_name, messages, plan, agent_id, calls, in_line
            )
    except (CompactionSkipped, CompactionTransientFailure):
        if spilled is None:
            raise
        by, compacted = "spill", spilled
    else:
        if history_dir is not None:
            try:
                kept = await asyncio.to_thread(
                    _save_history, plan.middle, history_dir, number
                )
                facts = "\n".join(filter(None, [facts, kept]))
            except (OSError, ValueError) as e:
                # (A full disk: the summary still stands.)
                logger.warning("saving %s's history failed: %s", target_name, e)
        compacted = _splice(plan, summary, by=by, facts=facts)
    if outcome is not None:
        outcome["by"] = by
    return compacted
