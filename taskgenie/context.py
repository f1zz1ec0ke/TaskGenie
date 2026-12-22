"""Context window management: token counting + tool-output dumping.

This module is the seam where TaskGenie keeps long-running agents from
blowing through their model's context window. Two complementary tools:

1. `count_tokens(messages)` -- rough token estimate (3-char heuristic).
   Cheap, no dependencies; can be swapped for a real tokenizer later
   without changing call sites. Used by `agent.run()` to decide when to
   compact before an LLM call.

2. `dump_large_tool_result(...)` -- when a tool reply is bigger than
   `CONFIG.dump_tool_output_above_bytes`, write the full content to a
   file in the agent's scratch dir and return a one-line pointer string
   for the in-memory message. Generic across all tools (built-in + MCP)
   so a single chokepoint covers everything. Agents who need the full
   text later can `read_file` the pointer.

A 3-char-per-token heuristic optimises for code a bit (tokens average
~3.5-4 chars in English, less for code), which is fine for a safety
budget. The compaction threshold is set conservatively (80% of the
window by default) so the slack absorbs heuristic error.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from taskgenie.config import CONFIG
from taskgenie.images import url_tokens

CHARS_PER_TOKEN = 3  # heuristic; tune as needed


def whole_text(text: str) -> str:
    """`text` with no half characters in it: a UTF-16 surrogate alone -- a
    model wrote "\\ud83d", half an emoji; a file's name that isn't UTF-8 has
    them for its odd bytes -- can't be encoded, so one failed everything it
    went into: the files written from it, and every later request with it in
    the history. A pair that came in two pieces is one character again; a
    lone half becomes U+FFFD."""
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    return text


def whole_values(value: Any) -> Any:
    """`whole_text` on every string in a call's arguments, or a message."""
    if isinstance(value, str):
        return whole_text(value)
    if isinstance(value, dict):
        return {whole_text(str(k)): whole_values(v) for k, v in value.items()}
    if isinstance(value, list):
        return [whole_values(v) for v in value]
    return value


def count_tokens(messages: list[dict[str, Any]]) -> int:
    """Estimate the token count of a chat messages list.

    Covers `content` (string OR list-of-parts), `tool_calls` with their
    `function.name` + `function.arguments`, and the tiny constants for
    role markers. The result is intentionally a SAFE upper bound -- we'd
    rather compact a turn early than discover the limit by 4xx.
    """
    total_chars = 0
    for msg in messages:
        # Tiny constant for the role + bookkeeping (e.g. tool_call_id).
        total_chars += 20

        content = msg.get("content", "")
        if isinstance(content, str):
            total_chars += len(content)
        elif isinstance(content, list):
            # Some providers nest content as a list of {type, text} parts;
            # a picture (view_image) costs what the model spends on it.
            for part in content:
                if isinstance(part, dict) and part.get("type") == "image_url":
                    url = str((part.get("image_url") or {}).get("url", ""))
                    total_chars += url_tokens(url) * CHARS_PER_TOKEN
                elif isinstance(part, dict):
                    total_chars += len(str(part.get("text", "")))
                else:
                    total_chars += len(str(part))

        # The model's thinking, when it's sent back with the turn.
        for field in ("reasoning_content", "reasoning"):
            value = msg.get(field)
            if isinstance(value, str):
                total_chars += len(value)

        for tc in msg.get("tool_calls", []) or []:
            fn = tc.get("function", {})
            total_chars += len(str(fn.get("name", "")))
            total_chars += len(str(fn.get("arguments", "")))

    # Round up so we never under-count.
    return (total_chars + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN


def count_tool_tokens(tools: list[dict[str, Any]] | None) -> int:
    """Estimate the tokens the tool schemas add to every request.

    Tool schemas ride along on every LLM call (several thousand tokens for
    the built-in worker set alone, more with MCP servers) but aren't part
    of `messages`, so `count_tokens` alone under-counts the real prompt.
    """
    if not tools:
        return 0
    chars = len(json.dumps(tools, separators=(",", ":")))
    return (chars + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN


def should_compact(
    messages: list[dict[str, Any]],
    ctx_window: int,
    pct: float,
    *,
    tools: list[dict[str, Any]] | None = None,
    known_tokens: int = 0,
) -> bool:
    """True if the next request would exceed `pct` (0..1) of the model's
    context window.

    The estimate is the larger of (a) the heuristic over `messages` plus
    the `tools` schemas and (b) `known_tokens`, a caller-supplied figure
    anchored on the provider's reported `prompt_tokens` from the previous
    call. Taking the max keeps the heuristic's safe-upper-bound behaviour
    while letting a real tokenizer count win when it's higher.
    """
    if ctx_window <= 0 or pct <= 0:
        return False
    estimate = max(count_tokens(messages) + count_tool_tokens(tools), known_tokens)
    return estimate >= int(ctx_window * pct)


_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_-]+")


# A result this long always stays inline: a pointer to it is hardly shorter,
# and reading a dumped part back must not be dumped again.
INLINE_BYTES = 2048

# How full of the window a tool's result may leave the history (0..1): the
# rest is for the reply, and for what the estimate misses.
_RESULTS_FILL = 0.95


def tool_output_limit_bytes() -> int:
    """Tool results longer than this are saved to scratch instead of kept
    inline (dump_large_tool_result): TASKGENIE_DUMP_OVER_BYTES (at least
    INLINE_BYTES; 0: no limit of its own), but never
    more than about a quarter of the context window. Servers often split
    their context across parallel slots, and one 60 KB file read in an
    8k-token conversation is an overflow compaction can't fix (the result
    sits in the recent messages it keeps whole)."""
    window_share = max(8192, int(CONFIG.ctx_window_tokens * 0.25 * CHARS_PER_TOKEN))
    if CONFIG.dump_tool_output_above_bytes == 0:
        return window_share
    return min(max(CONFIG.dump_tool_output_above_bytes, INLINE_BYTES), window_share)


def tool_result_room(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    known_tokens: int = 0,
) -> int:
    """How long a tool's result may be to still fit in the window with the
    history as it is now (counted as `should_compact` counts it). A quarter
    of the window each, six files read in one turn were half as much again
    as the window: refused, and nothing could be compacted -- they were all
    in the recent messages kept whole.

    A turn's first result may go past the mark agents compact at. Those after
    it stop one dumped part short of the mark: a batch stays among the recent
    messages, which can't be compacted, for the next two turns, and a part of
    what went to scratch must fit in each (`dumped_part_bytes`)."""
    used = max(count_tokens(messages) + count_tool_tokens(tools), known_tokens)
    room = (int(CONFIG.ctx_window_tokens * _RESULTS_FILL) - used) * CHARS_PER_TOKEN
    if CONFIG.compact_at_pct and messages and messages[-1].get("role") == "tool":
        mark = int(CONFIG.ctx_window_tokens * CONFIG.compact_at_pct)
        room = min(room, (mark - used) * CHARS_PER_TOKEN - dumped_part_bytes())
    return max(INLINE_BYTES, room)


def dumped_part_bytes(window: int | None = None) -> int:
    """How big the parts of a dumped result are: what fits between the mark
    an agent compacts at and _RESULTS_FILL, so that a part read back always
    fits (past the mark, it compacts first)."""
    gap = (_RESULTS_FILL - CONFIG.compact_at_pct) * (window or CONFIG.ctx_window_tokens)
    return min(tool_output_limit_bytes(), max(INLINE_BYTES, int(gap * CHARS_PER_TOKEN)))


def dump_large_tool_result(
    result_str: str,
    scratch_dir: str,
    turn_idx: int,
    call_id: str,
    tool_name: str,
    threshold_bytes: int,
    chunk_margin: int = 4096,
    part_bytes: int | None = None,
) -> tuple[str, list[str] | None]:
    """A result over `threshold_bytes`, saved to files of at most
    `part_bytes` (default: the threshold) less a margin: what the history
    gets instead, and the files. A shorter one as it is, and None."""
    if not result_str or len(result_str) <= threshold_bytes:
        return result_str, None

    from taskgenie.tools.work import _safe_path, _write_text_safe

    safe_call = _SAFE_NAME_RE.sub("", call_id)[:24] or "x"
    safe_tool = _SAFE_NAME_RE.sub("", tool_name)[:24] or "tool"
    call_hash = hashlib.sha1(call_id.encode("utf-8")).hexdigest()[:8]
    base = f"tool-t{turn_idx}-{safe_tool}-{safe_call}-{call_hash}"

    # (The margin scaled to a small threshold: 4,096 left 1-byte parts --
    # 20,000 files for 20 KB.)
    part = part_bytes or threshold_bytes
    chunk_size = max(1024, part - min(chunk_margin, part // 4))
    chunks = [
        result_str[i : i + chunk_size] for i in range(0, len(result_str), chunk_size)
    ]
    n = len(chunks)
    width = len(str(n))

    paths: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        filename = f"{base}-{idx:0{width}d}.log"
        # Never through a link: agents' code (in the runner) can change
        # the scratch folder while this writes (tools/work.py: _safe_open).
        target = _safe_path(scratch_dir, filename)
        _write_text_safe(target, Path(scratch_dir), chunk, "overwrite")
        paths.append(str(target))

    total_kb = max(1, len(result_str) // 1024)
    part_names = [f"{base}-{i:0{width}d}.log" for i in range(1, n + 1)]
    if n <= 12:
        how = "the parts in order: " + ", ".join(repr(p) for p in part_names)
    else:
        how = (
            f"{n} parts, {part_names[0]!r} through {part_names[-1]!r} "
            f"(part k is '{base}-<k>.log', zero-padded to {width} digits)"
        )
    pointer = (
        f"[tool output dumped: {total_kb}KB from {tool_name!r}, too large to "
        f"inline; split into {how}. Call `read_file` on each part in order and "
        f"concatenate the results to reconstruct the full output.]"
    )
    return pointer, paths
