"""Built-in worker tool schemas + dispatchers.

Dispatchers are registered with the global ToolRegistry and look up the
calling agent's scratch directory to scope file operations.
"""

from __future__ import annotations

import ast
import asyncio
import errno
import functools
import hashlib
import keyword
import logging
import os
import re
import shutil
import stat
import sys
import sysconfig
import threading
import time
import uuid
import zipfile
from collections.abc import Awaitable, Callable, Iterator
from pathlib import Path
from typing import IO, Any, TypeVar

from taskgenie.config import CONFIG
from taskgenie.images import (
    MAX_IMAGE_BYTES,
    ImageReply,
    data_url,
    image_info,
    too_big,
)
from taskgenie.tools import matcher
from taskgenie.tools.registry import REGISTRY

logger = logging.getLogger(__name__)
_T = TypeVar("_T")

# Env vars that always pass through to subprocesses. Everything else is stripped
# so secrets (API keys, etc.) don't leak into untrusted-by-default exec_code.
# Users can add more via TASKGENIE_EXEC_ENV_PASSTHROUGH=KEY1,KEY2.
_DEFAULT_PASSTHROUGH = {
    "PATH",
    "HOME",
    "LANG",
    "LC_ALL",
    "TZ",
    "TMPDIR",
    "TEMP",
    "TMP",
    # Where the installed browser is (the container's image sets it: without
    # it a snippet's Playwright looks in its own home and finds nothing), and
    # the globally installed Node packages (`require` finds them anywhere).
    "PLAYWRIGHT_BROWSERS_PATH",
    "NODE_PATH",
    # (The image's NODE_OPTIONS loads the hook that lets `import` find them.)
    "NODE_OPTIONS",
}
# After killing a timed-out snippet, wait at most this long for it.
_KILL_WAIT_SECONDS = 5.0
# Snippets running at once, in the whole process.
_EXEC_SLOTS = threading.BoundedSemaphore(max(1, CONFIG.exec_concurrency))
# A snippet's output: the first and last this-many bytes of each stream are
# kept; past _EXEC_OUTPUT_KILL_BYTES in total the snippet is stopped.
_EXEC_KEEP_BYTES = 128 * 1024
_EXEC_OUTPUT_KILL_BYTES = 64 * 1024 * 1024

_READ_FILE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "read_file",
        "description": (
            "Read a file from your PRIVATE scratch directory -- no other agent "
            "sees these. Returns the file contents as a string. Tool results too "
            "large to show inline are saved here: the reply names the files, read "
            "them in order. For SHARED deliverables, use read_workspace instead."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path relative to your scratch directory.",
                }
            },
            "required": ["path"],
        },
    },
}

_WRITE_FILE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "write_file",
        "description": (
            "Write content to a file in your PRIVATE scratch directory -- no "
            "other agent sees these. Creates parent directories as needed. "
            "For SHARED deliverables, use write_workspace instead."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path relative to your scratch directory.",
                },
                "content": {"type": "string"},
            },
            "required": ["path", "content"],
        },
    },
}

_EDIT_FILE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "edit_file",
        "description": (
            "Edit a file in your PRIVATE scratch directory: replace exactly one "
            "occurrence of `old_text` with `new_text` (a test harness, a script, "
            "notes). Use it instead of rewriting the whole file with `write_file`, or "
            "of string-replacing through `exec_code`. For SHARED workspace files, use "
            "`edit_workspace`.\n\n"
            "FAILURE MODES:\n"
            "  - file doesn't exist -> create it with `write_file`\n"
            "  - old_text not found -> your old_text differs from the file (whitespace, "
            "an earlier edit). `read_file` it and retry with the actual text.\n"
            "  - old_text found multiple times -> ambiguous. Include more surrounding "
            "context in old_text so it matches exactly once."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path relative to your scratch directory.",
                },
                "old_text": {
                    "type": "string",
                    "description": "Exact text to find. Must appear in the file exactly once.",
                },
                "new_text": {
                    "type": "string",
                    "description": "Replacement text.",
                },
            },
            "required": ["path", "old_text", "new_text"],
        },
    },
}

_READ_WORKSPACE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "read_workspace",
        "description": (
            "Read a file from the SHARED WORKSPACE. The workspace is where the team's "
            "deliverable artifacts live -- code, docs, art, anything the user will keep. "
            "Use this to verify what other agents have produced, or to extend an existing "
            "file. Distinct from `read_file` (your private scratch).\n"
            "The first line says which version you read: `[workspace/path: bytes, lines, "
            "sha256, modified]` -- cite the sha when you report on it, and compare it "
            "with a later read to see whether someone changed the file.\n"
            "A big file: read only the lines you need (`start_line` / `end_line`; "
            "`search_workspace` finds them) instead of all of it -- checking a 3-line "
            "edit in a 30 KB doc costs ~100 tokens instead of ~8,000."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path relative to the workspace root.",
                },
                "start_line": {
                    "type": "integer",
                    "description": "First line to show (1-based). Default: the start.",
                },
                "end_line": {
                    "type": "integer",
                    "description": "Last line to show (inclusive). Default: the end.",
                },
            },
            "required": ["path"],
        },
    },
}

_VIEW_IMAGE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "view_image",
        "description": (
            "Look at a picture yourself: a screenshot you took (Playwright's "
            "`page.screenshot(path=...)`), a chart you plotted, art someone made. "
            "The picture comes back as this call's result and you see it. Use it to "
            "check what's actually on screen -- a blank canvas, text cut off or "
            "blurry, wrong colours, overlapping elements -- which tests that only "
            "read the DOM miss. PNG, JPEG, GIF or WebP, up to 8 MB. Each picture "
            "stays in your history (about 1 token per 32x32 pixels: a 1280x720 "
            "screenshot is ~900), so look at the ones you need.\n\n"
            "Failure modes:\n"
            "1. `no such file` -- the path is relative to the area's root; "
            "`list_workspace` shows the workspace, and a snippet's own folder is "
            "your scratch (`exec_code` runs there: area='scratch').\n"
            "2. `not a picture` -- an SVG, HTML page or PDF isn't a bitmap: open it "
            "in the browser and screenshot it, then view the screenshot.\n"
            "3. `too large` -- screenshot the part you need (`clip=` or an element's "
            "`screenshot()`), a smaller viewport, or JPEG (`type='jpeg'`)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path of the picture, relative to the area's root.",
                },
                "area": {
                    "type": "string",
                    "enum": ["workspace", "scratch"],
                    "description": (
                        "'workspace' (default): the shared deliverables folder. "
                        "'scratch': your own folder, where `exec_code` snippets run."
                    ),
                },
            },
            "required": ["path"],
        },
    },
}

_WRITE_WORKSPACE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "write_workspace",
        "description": (
            "Write a BRAND-NEW file into the SHARED WORKSPACE -- the directory of REAL "
            "deliverables the user will end up with (e.g. game.py, index.html, README.md, "
            "assets/...). Workers use this when CREATING a new file artifact. Creates "
            "parent directories as needed. Distinct from `write_file` (your private "
            "scratch for intermediate work).\n\n"
            "IF YOU ARE MODIFYING AN EXISTING FILE, USE `edit_workspace` INSTEAD, NOT "
            "THIS TOOL. A read_workspace + write_workspace(mode='overwrite') sequence is "
            "the textbook lost-update bug; another agent's changes silently disappear. "
            "edit_workspace can't do that.\n\n"
            "MODES (chooses how to handle an existing file at the same path):\n"
            "  - 'create' (DEFAULT, almost always the right choice): FAILS if the file "
            "already exists. Catches accidental clobbers loud rather than silent. If you "
            "got 'file exists', SWITCH TO `edit_workspace` -- do NOT retry with overwrite.\n"
            "  - 'overwrite': replaces existing content WHOLESALE -- only a version you "
            "have seen: you read it (`read_workspace` or `file_info`) or wrote it, and "
            "nobody changed it since. Otherwise it's refused ('you haven't seen this "
            "version'): someone else's work would be lost. To change part of a file, "
            "`edit_workspace`; to replace it whole, read it, then overwrite.\n"
            "  - 'append': appends to the existing file (creates if missing). Safe for "
            "log-style additions where order matters and no rewriting is needed."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path relative to the workspace root, e.g. 'src/game.py' or 'README.md'.",
                },
                "content": {"type": "string"},
                "mode": {
                    "type": "string",
                    "enum": ["create", "overwrite", "append"],
                    "description": "How to handle an existing file. Defaults to 'create'.",
                },
            },
            "required": ["path", "content"],
        },
    },
}

_EDIT_WORKSPACE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "edit_workspace",
        "description": (
            "Make a SURGICAL edit to an existing workspace file: replace exactly one "
            "occurrence of `old_text` with `new_text`. Reads the file, validates that "
            "`old_text` appears EXACTLY ONCE, then atomically writes the modified content "
            "back. \n\n"
            "Use this for: modifying existing files (a teammate's draft, a config, a "
            "code section). Always preferable to `write_workspace(mode='overwrite')` for "
            "edits because it can't accidentally discard work you didn't read.\n\n"
            "FAILURE MODES:\n"
            "  - file doesn't exist -> use `write_workspace(mode='create')`\n"
            "  - old_text not found -> the file changed since you read it (another worker "
            "edited it), OR your old_text is wrong. Re-read the file and try again.\n"
            "  - old_text found multiple times -> ambiguous. Include more surrounding "
            "context in old_text to make it unique.\n\n"
            "This is your safe tool for read-modify-write cycles; concurrent edits to the "
            "same file will surface as conflict errors (you re-read, you retry) rather "
            "than as silent data loss."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path relative to the workspace root.",
                },
                "old_text": {
                    "type": "string",
                    "description": "Exact text to find. Must appear in the file exactly once.",
                },
                "new_text": {
                    "type": "string",
                    "description": "Replacement text.",
                },
            },
            "required": ["path", "old_text", "new_text"],
        },
    },
}

_LIST_WORKSPACE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "list_workspace",
        "description": (
            "List the files in the shared workspace, with byte sizes. Use this to "
            "discover what teammates have produced, to verify a subordinate actually "
            "delivered files (not just claimed to in their report), or to plan how a new "
            "file should fit alongside the existing ones. In a big workspace, list only "
            "the folder you need (`path`) and how deep (`depth`): the whole tree can be "
            "thousands of lines."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "A folder to list (relative to the workspace root). Default: everything.",
                },
                "depth": {
                    "type": "integer",
                    "description": "Levels of folders to show (1 = just its files and subfolders with their file counts). Default: all.",
                },
            },
        },
    },
}

_SEARCH_WORKSPACE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search_workspace",
        "description": (
            "Find text in the shared workspace's files: every matching line as "
            "`path:line: text`, long lines cut down to the match. Instant next to "
            "reading whole files -- find the lines, then `read_workspace` with "
            "`start_line` / `end_line` for the context.\n"
            "Plain text by default (`?bikeHD=1000` finds itself); `regex: true` for a "
            "Python regular expression, matched against each line on its own. "
            "Dependency and cache folders (node_modules, __pycache__, ...) and binary "
            "files are skipped; other files it didn't look into (over 8 MB, unreadable) "
            "are named under 'Not searched'.\n"
            "Failure modes:\n"
            "1. 'bad regex' -- fix the pattern, or search plain text.\n"
            "2. Too many matches -- narrow `path` or the pattern; the count of all "
            "matches is still given.\n"
            "3. 'Not searched: big.log' -- a big file is searched when you give it as "
            "`path` (up to 64 MB; a bigger one: grep in a snippet).\n"
            "4. 'has a line break' -- lines are matched one at a time: search for one "
            "line of the text, then `read_workspace` around it.\n"
            "5. 'took too long' -- the regex tries too many combinations (`(a+)+`, "
            "several `.*` on a very long line). Drop a leading `.*`, write `[^;]*` or "
            "`.{0,100}` for `.*`, or search a plain text the line has."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "What to find."},
                "path": {
                    "type": "string",
                    "description": "A folder or file to search in (relative to the workspace root). Default: everything.",
                },
                "regex": {
                    "type": "boolean",
                    "description": "Treat the pattern as a regular expression. Default false.",
                },
                "ignore_case": {"type": "boolean", "description": "Default false."},
                "max_matches": {
                    "type": "integer",
                    "description": f"Most matching lines to show (default 50, max {300}).",
                },
            },
            "required": ["pattern"],
        },
    },
}

_FILE_INFO_SCHEMA = {
    "type": "function",
    "function": {
        "name": "file_info",
        "description": (
            "Identify workspace files without reading them: bytes, lines, md5, sha256 "
            "and modified time of each -- or, for a folder, every file in it with its "
            "sha256 and one digest of the whole folder (to check a tree didn't change "
            "between two moments; a file it couldn't read is named: the digest doesn't "
            'cover that one). Use it to verify a gate or a claim ("the file is '
            '650220ed...") directly, instead of asking someone to run md5sum. Files of '
            "any size; a big folder takes a while (every byte is read)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Files or folders, relative to the workspace root (up to 50).",
                },
            },
            "required": ["paths"],
        },
    },
}

_WORKSPACE_HISTORY_SCHEMA = {
    "type": "function",
    "function": {
        "name": "workspace_history",
        "description": (
            "The workspace's history: TaskGenie commits it each time a worker finishes "
            "a task (author: the worker, message: its task). Newest first, each with its "
            "commit id, time, author and how much it changed. Give `path` for one file "
            "or folder's history. Use the ids with `workspace_diff` (what changed) and "
            "`restore_workspace` (put a file back: workers have it; if you lead a team, ask "
            "a worker to restore the file).\n"
            "'NOT IN THIS HISTORY' names what it can't keep: a folder that is a git "
            "repository of its own (`git init` or `git clone` made it: its own `git log` "
            "has its past, or delete its `.git` to have it kept here), what a "
            "`.gitignore` names (take it out of there to have it kept), and files that "
            "can't be read."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "A file or folder. Default: everything.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Most commits (default 20, max 200).",
                },
            },
        },
    },
}

_WORKSPACE_DIFF_SCHEMA = {
    "type": "function",
    "function": {
        "name": "workspace_diff",
        "description": (
            "What changed in the workspace, as a diff: by default, everything changed "
            "since the last commit (work not committed yet, new files included). "
            "`since`: a commit id from "
            "`workspace_history` (or HEAD~3) -- changes from then to now; add `until` "
            "for between two commits. `stat: true` for just the files and line counts "
            "(start there on a big change). Use it to see exactly what a teammate or "
            "fixer changed instead of re-reading whole files, or to prove tests "
            "weren't touched (an empty diff of tests/). 'NOT IN THIS HISTORY' names what "
            "it can't compare (see `workspace_history`): look at those files themselves."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "A file or folder. Default: everything.",
                },
                "since": {
                    "type": "string",
                    "description": "A commit id. Default: the last commit.",
                },
                "until": {
                    "type": "string",
                    "description": "A commit id: compare with that commit instead of the files as they are now.",
                },
                "stat": {
                    "type": "boolean",
                    "description": "Just files and counts. Default false.",
                },
            },
        },
    },
}

_RESTORE_WORKSPACE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "restore_workspace",
        "description": (
            "Put a workspace file back as it was at a commit (`workspace_history` "
            "lists them): a revert. The file as it is now is committed first, so "
            "nothing is lost -- restoring is undoable the same way.\n"
            "Failure modes:\n"
            "1. 'not in that commit' -- the file didn't exist then (check "
            "`workspace_history` with its path), or the history can't keep it (it says "
            "so).\n"
            "2. 'not a commit' -- use an id from `workspace_history`.\n"
            "3. 'is a folder in that commit' -- restore the files it names, one call "
            "each.\n"
            "4. 'would lose it' -- the file as it is now can't be committed (a "
            "`.gitignore` names it, say): copy it somewhere else first, delete it, then "
            "restore."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "The file, relative to the workspace root.",
                },
                "commit": {
                    "type": "string",
                    "description": "The commit id to restore it from.",
                },
            },
            "required": ["path", "commit"],
        },
    },
}

_COPY_TO_WORKSPACE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "copy_to_workspace",
        "description": (
            "Copy a file from your PRIVATE scratch directory INTO the SHARED workspace. "
            "Use this when you've prepared a deliverable in scratch (e.g. `exec_code` "
            "generated `out.bin`, you scaffolded with `cookiecutter`, you decoded a "
            "fetch response) and want to promote it to the workspace as the final "
            "artifact. Bytes never travel through your message history -- this is the "
            "right tool for binary or large content that would explode `read_file` + "
            "`write_workspace` round-trips.\n\n"
            "MODES (chooses how to handle an existing file at the destination):\n"
            "  - 'create' (DEFAULT): FAILS if workspace/<dest_workspace_path> already "
            "exists. Catches accidental clobbers. If you genuinely intend to replace, "
            "retry with mode='overwrite'.\n"
            "  - 'overwrite': replaces the workspace file -- only a version you have "
            "seen: you took it with `copy_from_workspace`, read it (`read_workspace` or "
            "`file_info`) or wrote it, and nobody changed it since. Otherwise it's "
            "refused ('you haven't seen this version'): look at it as it is now, bring "
            "what changed into your copy, then overwrite. Use `edit_workspace` for "
            "surgical changes."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "scratch_path": {
                    "type": "string",
                    "description": "Source path relative to your scratch directory.",
                },
                "workspace_path": {
                    "type": "string",
                    "description": "Destination path relative to the workspace root.",
                },
                "mode": {
                    "type": "string",
                    "enum": ["create", "overwrite"],
                    "description": "How to handle an existing workspace file. Defaults to 'create'.",
                },
            },
            "required": ["scratch_path", "workspace_path"],
        },
    },
}

_COPY_FROM_WORKSPACE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "copy_from_workspace",
        "description": (
            "Copy a file from the SHARED workspace INTO your PRIVATE scratch directory. "
            "Use this when you need to work on a deliverable locally (e.g. modify a "
            "teammate's draft before running tests, post-process a binary asset, stage "
            "a file as exec_code input) without going through `read_workspace` -> "
            "`write_file` -- bytes stay off the LLM context.\n\n"
            "Always replaces the scratch destination if it exists (your scratch is "
            "private). Counts as having seen the file: change your copy, then "
            "`copy_to_workspace(..., mode='overwrite')` puts it back -- unless someone "
            "changed the workspace's file meanwhile, which refuses it."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "workspace_path": {
                    "type": "string",
                    "description": "Source path relative to the workspace root.",
                },
                "scratch_path": {
                    "type": "string",
                    "description": "Destination path relative to your scratch directory.",
                },
            },
            "required": ["workspace_path", "scratch_path"],
        },
    },
}


def _duration(seconds: int) -> str:
    """60 -> "1 min", 1800 -> "30 min", 90 -> "90 s", 7200 -> "2 h"."""
    if seconds % 3600 == 0:
        return f"{seconds // 3600} h"
    if seconds % 60 == 0:
        return f"{seconds // 60} min"
    return f"{seconds} s"


# The time limit, in both exec tools' descriptions: an agent plans a long
# test run around it instead of finding it when the run is killed.
_EXEC_LIMIT = (
    f"A snippet may run for up to {_duration(CONFIG.exec_timeout_seconds)} "
    "(waiting for a free runner doesn't count); past that it's killed and you get "
    "the output so far (its beginning and its end). Work that could take longer, "
    "or that you want to watch while it runs: start_job runs it in the "
    "background, and job_status shows its output as it goes."
)


_EXEC_CODE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "exec_code",
        "description": (
            "Execute a short Python or shell snippet IN YOUR SCRATCH directory (CWD = "
            "scratch). Use this for intermediate computation that produces no shared "
            "artifact -- quick calculations, validating a regex, scratch-only file "
            "transforms.\n\n"
            "If you want to RUN a deliverable file you wrote to the shared workspace "
            "via `write_workspace` (e.g. test that game.py runs), use `exec_workspace` "
            "instead -- its CWD is the workspace so `python game.py` just works.\n\n"
            "Env is scrubbed (PATH/HOME/LANG-style only, plus $TASKGENIE_WORKSPACE / "
            "$TASKGENIE_SCRATCH as escape hatches if you need to reach the other dir). "
            "State does NOT persist between calls — write to a file via write_file if "
            "you need to keep something. Anything the snippet starts (a server, a "
            "background process) is stopped when it returns: to keep one running "
            "between calls use start_job; or start and test it within one "
            "snippet. Snippets run in a container of their own, with internet access: "
            "if a download fails, say so in your report instead of retrying.\n\n"
            + _EXEC_LIMIT
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "language": {
                    "type": "string",
                    "enum": ["python", "shell"],
                    "description": "Optional: guessed from the code when left out.",
                },
                "code": {"type": "string"},
            },
            "required": ["code"],
        },
    },
}

_EXEC_WORKSPACE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "exec_workspace",
        "description": (
            "Execute a short Python or shell snippet IN THE SHARED WORKSPACE directory "
            "(CWD = workspace). Use this for any work where the snippet must SEE or "
            "PRODUCE shared deliverables:\n"
            "  - run/test existing artifacts: `python game.py`, `pytest`, `node server.js`\n"
            "  - generate scaffolding INTO workspace: `npm init -y`, `cookiecutter ...`, "
            "`git clone ... .`, `cargo init`\n"
            "Relative paths in your snippet resolve against the workspace root, so "
            "portable commands just work.\n\n"
            "The mirror of `exec_code` (which runs in scratch). Same env-scrub "
            "semantics. State does NOT persist between calls. Env vars "
            "`$TASKGENIE_WORKSPACE` (the CWD's absolute path) and `$TASKGENIE_SCRATCH` "
            "(your private dir) are BOTH exposed, so a snippet that reads from one and "
            "writes to the other can.\n\n"
            "Use `exec_code` instead when your snippet doesn't touch workspace at all "
            "-- quick math, regex check, scratch-only file transform.\n\n" + _EXEC_LIMIT
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "language": {
                    "type": "string",
                    "enum": ["python", "shell"],
                    "description": "Optional: guessed from the code when left out.",
                },
                "code": {"type": "string"},
            },
            "required": ["code"],
        },
    },
}


_PATH_FORBIDDEN_RE = re.compile(r"[\x00-\x1f\x7f]")
# What a path escaping its folder is told: (the folder, how to reach the other).
_AREAS = {
    "scratch": (
        "your scratch dir",
        "the shared workspace is reached with "
        + "read_workspace / write_workspace / edit_workspace",
    ),
    "workspace": (
        "the workspace",
        "your private scratch files are reached with "
        + "read_file / write_file / edit_file",
    ),
}


def _safe_path(scratch_dir: str, rel_path: str, area: str = "scratch") -> Path:
    bad = _PATH_FORBIDDEN_RE.search(rel_path)
    if bad is not None:
        raise ValueError(
            f"path contains control character {bad.group()!r} (0x"
            f"{ord(bad.group()):02x}): {rel_path!r}"
        )
    _make_dirs(scratch_dir)
    base = Path(scratch_dir).resolve()
    target = (base / rel_path).resolve()
    # Use parents-containment (NOT str.startswith) so a sibling whose
    # name shares a prefix with base -- e.g. /tmp/scratch-evil vs
    # /tmp/scratch -- is correctly rejected. target == base is also fine.
    if target != base and base not in target.parents:
        where, other = _AREAS.get(area, ("its folder", ""))
        raise ValueError(
            f"{rel_path!r} leads outside {where}: paths are relative to {where} "
            f"and stay inside it.{' (' + other + '.)' if other else ''}"
        )
    return target


# Opening a folder on the way to a file: never through a link.
_DIR_FLAGS = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC


def _trusted_roots() -> list[Path]:
    """Folders agents' code can't replace: the work folder (scratch, homes)
    and the projects folder. In the container they're mounts, which a
    snippet in the runner can't swap for anything; below them it can change
    anything, any time."""
    from taskgenie.session import _projects_root

    return [Path(os.path.abspath(CONFIG.work_dir)), _projects_root()]


def _anchor_of(path: Path) -> Path:
    """The trusted root `path` is in (as written: no link resolved), or the
    path itself outside them (a test's temporary folder)."""
    for root in _trusted_roots():
        if path == root or root in path.parents:
            return root
    return path


def _open_dir(anchor: Path, parts: tuple[str, ...], create: bool = False) -> int:
    """Open the folder `anchor`/`parts`, going through each name without
    following a link (making missing folders if `create`): a folder an
    agent's snippet turned into a link -- to TaskGenie's own data, from in
    here -- is refused, not followed, even if it's swapped in after a path
    was checked."""
    if create:
        anchor.mkdir(parents=True, exist_ok=True)
    fd = os.open(anchor, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        for part in parts:
            if create:
                try:
                    os.mkdir(part, dir_fd=fd)
                except FileExistsError:
                    pass
            try:
                nxt = os.open(part, _DIR_FLAGS, dir_fd=fd)
            except OSError as e:
                if e.errno in (errno.ELOOP, errno.ENOTDIR):
                    raise _UnsafeOpenError(
                        e.errno,
                        f"refused: {part!r} in the path is a link or a file, not a folder",
                    ) from None
                raise
            os.close(fd)
            fd = nxt
        return fd
    except BaseException:
        os.close(fd)
        raise


def _make_dirs(path: str | Path) -> None:
    """`mkdir -p` for a folder under a trusted root, never through a link."""
    lexical = Path(os.path.abspath(path))
    anchor = _anchor_of(lexical)
    os.close(_open_dir(anchor, lexical.relative_to(anchor).parts, create=True))


def _route(p: Path, base: Path | str) -> tuple[Path, tuple[str, ...]]:
    """How an open of `p` (a path `_safe_path` returned for `base`) goes:
    the trusted root it starts from, and the names from there to `p`."""
    lexical = Path(os.path.abspath(base))
    try:
        rel = p.relative_to(Path(base).resolve())
    except ValueError:
        raise _UnsafeOpenError(
            errno.EXDEV, f"refused: {p!r} leads outside {str(lexical)!r}"
        ) from None
    anchor = _anchor_of(lexical)
    parts = (lexical / rel).relative_to(anchor).parts
    if not parts:
        raise _UnsafeOpenError(errno.EISDIR, f"refused: {p!r} is a folder")
    return anchor, parts


def _make_parents(p: Path, base: Path | str) -> None:
    """Make `p`'s missing parent folders inside `base`, never through a
    link (see `_open_dir`)."""
    anchor, parts = _route(p, base)
    os.close(_open_dir(anchor, parts[:-1], create=True))


# The most read_file / read_workspace return: a bigger file is read in part
# from a snippet (head, tail, grep). Whole, it held hundreds of MB in the
# process every session shares, and came back in thousands of pieces.
READ_MAX_BYTES = 4 * 1024 * 1024
# The biggest file read_workspace reads part of (start_line / end_line).
RANGE_MAX_BYTES = 64 * 1024 * 1024


class _TooLargeError(OSError):
    """A file over READ_MAX_BYTES (see `_read_text_safe`)."""


class _UnsafeOpenError(OSError):
    """Raised by `_safe_open` when the post-open verification detects a
    hardlink, a parent-component symlink traversal, or any other path
    escape. Distinct from ELOOP (leaf symlink, caught by O_NOFOLLOW) so
    dispatchers can produce a precise error message for the agent.
    """


def _safe_open(p: Path, base: Path, base_flags: int, perm: int = 0o666) -> int:
    """Open `p` (inside `base`) defensively. Agents' code, in the runner,
    can change anything in the workspace and scratch while TaskGenie works
    there -- in TaskGenie's container, where a link could lead to its own
    data:

      1. Every folder on the way is opened without following a link, from a
         root agents can't replace (`_open_dir`): one swapped in after the
         path was checked is refused, not followed.
      2. The file itself too (`O_NOFOLLOW`).
      3. Only a regular file: a named pipe would block the open (so it's
         non-blocking, then refused), a device or folder is refused.
      4. Not a hardlink (`st_nlink > 1`): another name for a file elsewhere.

    O_TRUNC is applied only after the checks; a file this open created
    (O_EXCL) is removed again if they refuse it. Files are created 0644
    (after the umask): readable on your machine, whatever its user's id.
    """
    anchor, parts = _route(p, base)
    flags = base_flags | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    defer_trunc = bool(flags & os.O_TRUNC)
    flags &= ~os.O_TRUNC
    created_excl = bool(flags & os.O_EXCL) and bool(flags & os.O_CREAT)
    dir_fd = _open_dir(anchor, parts[:-1])
    try:
        fd = os.open(parts[-1], flags, perm, dir_fd=dir_fd)
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode):
                raise _UnsafeOpenError(
                    errno.EINVAL,
                    f"refused: {p!r} is not a regular file (a pipe, device or folder)",
                )
            if st.st_nlink > 1:
                raise _UnsafeOpenError(
                    errno.EMLINK,
                    f"refused: {p!r} is a hardlink (st_nlink={st.st_nlink}); "
                    "multiple paths reference this inode, distrust for I/O",
                )
            if defer_trunc:
                os.ftruncate(fd, 0)
        except BaseException:
            if created_excl:
                try:
                    os.unlink(parts[-1], dir_fd=dir_fd)
                except OSError:
                    pass
            os.close(fd)
            raise
        return fd
    finally:
        os.close(dir_fd)


def replace_safe(
    p: Path, base: Path | str, data: bytes, mode: int | None = None
) -> None:
    """`_replace_with`, with `data`."""

    def write(fd: int) -> int:
        view = memoryview(data)
        while view:
            view = view[os.write(fd, view) :]
        return len(data)

    _replace_with(p, base, write, mode)


def _replace_with(
    p: Path, base: Path | str, write: Callable[[int], int], mode: int | None = None
) -> int:
    """Replace `p` (inside `base`) with `data` atomically: a new file beside
    it, renamed over it -- both relative to its folder's handle, opened
    never through a link (`_open_dir`), so neither can land elsewhere. A
    reader sees the old file or the new one, never half; a crash leaves the
    old one. A link planted at `p` is replaced, not written through. `mode`:
    the new file's (default 0644 after the umask)."""
    anchor, parts = _route(p, base)
    dir_fd = _open_dir(anchor, parts[:-1])
    # (Cut by bytes: 100 characters of a CJK name are 300 bytes, past a
    # file name's 255 -- the file system's bytes: a name that isn't UTF-8
    # raised.)
    stem = os.fsdecode(os.fsencode(parts[-1])[:100])
    tmp = f".{stem}.{uuid.uuid4().hex[:12]}.tg-tmp"
    try:
        fd = os.open(
            tmp,
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW | os.O_CLOEXEC,
            0o666 if mode is None else mode,
            dir_fd=dir_fd,
        )
        try:
            if mode is not None:
                os.fchmod(fd, mode)  # (not narrowed by the umask)
            written = write(fd)
            os.fsync(fd)
        finally:
            os.close(fd)
        os.replace(tmp, parts[-1], src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        return written
    except BaseException:
        try:
            os.unlink(tmp, dir_fd=dir_fd)
        except OSError:
            pass
        raise
    finally:
        os.close(dir_fd)


def _write_text_safe(p: Path, base: Path, content: str, mode: str) -> None:
    """UTF-8 write defended against symlink + hardlink + parent-TOCTOU.

    `mode` chooses the open semantics:
      - 'create'    -> O_CREAT|O_EXCL  (fails if exists, atomically)
      - 'overwrite' -> replaced whole (`replace_safe`), never truncated in place
      - 'append'    -> O_CREAT|O_APPEND
    """
    if mode == "create":
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    elif mode == "overwrite":
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    elif mode == "append":
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
    else:
        raise ValueError(f"unknown write mode: {mode!r}")

    # (Before there's a file: text that can't be encoded -- half an emoji --
    # left an empty one, and the retry was told it exists.)
    data = content.encode("utf-8")
    if mode == "overwrite":
        # Replaced whole (like an edit), never truncated in place: a snippet
        # read half a file meanwhile, and a write that failed (a full disk)
        # had already lost the old one. Its mode kept.
        replace_safe(p, base, data, _existing_mode(p, base))
        return
    fd = _safe_open(p, base, flags)
    try:
        view = memoryview(data)
        while view:
            n = os.write(fd, view)
            view = view[n:]
    finally:
        os.close(fd)


def _existing_mode(p: Path, base: Path) -> int | None:
    """The permission bits of the file at `p`, if there's one to replace
    (None: there's none). A link or a hardlink there raises, as an
    overwrite in place refused it -- the agent is told what's there."""
    try:
        fd = _safe_open(p, base, os.O_RDONLY)
    except FileNotFoundError:
        return None
    try:
        return stat.S_IMODE(os.fstat(fd).st_mode)
    finally:
        os.close(fd)


def _read_text_safe(p: Path, base: Path, limit: int | None = None) -> str:
    """UTF-8 read with the same safety guarantees as `_write_text_safe`.

    Raises FileNotFoundError when `p` doesn't exist (caller maps to a
    friendly tool error string); raises `_UnsafeOpenError` on hardlink
    or parent-symlink traversal.
    """
    return _read_bytes_safe(p, base, limit)[0].decode("utf-8")


def _read_bytes_safe(
    p: Path, base: Path, limit: int | None = None
) -> tuple[bytes, os.stat_result]:
    """`_read_text_safe`'s bytes, and the file's stat as opened."""
    fd = _safe_open(p, base, os.O_RDONLY)
    try:
        st = os.fstat(fd)
        if limit is not None and (size := st.st_size) > limit:
            raise _TooLargeError(errno.EFBIG, f"{size} bytes")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 1 << 16)
            if not chunk:
                break
            total += len(chunk)
            # (A file that keeps growing -- a snippet still writing it --
            # is cut off here too, not only by its size when opened.)
            if limit is not None and total > limit:
                raise _TooLargeError(errno.EFBIG, f"over {limit} bytes")
            chunks.append(chunk)
    finally:
        os.close(fd)
    return b"".join(chunks), st


def _path_safety_error(label: str, e: OSError) -> str | None:
    """Map an OSError from `_safe_open` to a friendly agent-facing error
    string, or None if it's not a path-safety error (caller should re-raise).
    """
    if isinstance(e, _TooLargeError):
        return (
            f"ERROR: {label} is too large to read whole ({e.strerror}; the most is "
            f"{READ_MAX_BYTES // (1024 * 1024)} MB). Read the part you need from a "
            "snippet instead: head, tail or grep (exec_code / exec_workspace), or "
            "Python reading a slice of it."
        )
    if isinstance(e, _UnsafeOpenError):
        return f"ERROR: refused unsafe path at {label!r}: {e.strerror}"
    if e.errno in (errno.ENXIO, errno.EISDIR):
        # A named pipe nobody reads (its write-open fails), or a folder.
        return f"ERROR: refused {label!r}: it is not a regular file (a pipe, device or folder)"
    if e.errno == errno.ELOOP:
        return (
            f"ERROR: refused to follow symlink at {label!r}. "
            "TaskGenie writes never traverse symlinks at the leaf path."
        )
    return None


def _scratch_base(agent: Any) -> Path:
    return Path(agent.scratch_dir)


async def _read_file(agent: Any, args: dict[str, Any]) -> str:
    return await asyncio.to_thread(_read_file_io, agent, args)


def _own_area(agent: Any, path: str) -> str | None:
    """The area an absolute path is in -- 'scratch' or 'workspace' -- if
    it's inside one of the agent's own folders (a path a snippet printed);
    None for a relative path, or one elsewhere."""
    if not os.path.isabs(path):
        return None
    for area, folder in (
        ("scratch", getattr(agent, "scratch_dir", None)),
        ("workspace", getattr(agent, "workspace_dir", None)),
    ):
        if folder:
            root = os.path.abspath(folder)
            if os.path.abspath(path) == root or os.path.abspath(path).startswith(
                root + os.sep
            ):
                return area
    return None


_Dispatcher = Callable[[Any, dict[str, Any]], Awaitable[Any]]


def _workspace_paths(key: str) -> Callable[[_Dispatcher], _Dispatcher]:
    """For a tool whose argument `key` is a workspace path (or a list): an
    absolute one inside the agent's workspace -- a snippet printed it, or
    `list_workspace` its root -- becomes the relative path it stands for. What
    a tool looks up, and what's remembered of a file (seen, written), is by
    that."""

    def relative(agent: Any, path: Any) -> Any:
        if isinstance(path, str) and _own_area(agent, path) == "workspace":
            return os.path.relpath(path, os.path.abspath(agent.workspace_dir))
        return path

    def wrap(tool: _Dispatcher) -> _Dispatcher:
        @functools.wraps(tool)
        async def run(agent: Any, args: dict[str, Any]) -> Any:
            given = args.get(key)
            if isinstance(given, list):
                args = {**args, key: [relative(agent, x) for x in given]}
            elif given is not None:
                args = {**args, key: relative(agent, given)}
            return await tool(agent, args)

        return run

    return wrap


def _in_other_area(agent: Any, rel: str, area: str) -> str:
    """For a "not found": a note if `rel` is a file in the agent's other
    folder (a live run edited a workspace file with edit_file, and was told
    to create it with write_file). Empty if not."""
    try:
        if area == "scratch":
            base = getattr(agent, "workspace_dir", None)
            if not base:
                return ""
            other, tools = Path(base), "`read_workspace` / `edit_workspace`"
            where = "the shared workspace"
        else:
            other, tools = _scratch_base(agent), "`read_file` / `edit_file`"
            where = "your scratch"
        fd = _safe_open(_safe_path(str(other), rel), other, os.O_RDONLY)
    except (OSError, ValueError):
        return ""
    os.close(fd)
    return f" It IS in {where}, though: use {tools} for it."


def _read_file_io(agent: Any, args: dict[str, Any]) -> str:
    if _own_area(agent, args["path"]) == "workspace":
        # (An absolute path into the workspace: read it there.)
        return _read_workspace_io(agent, args)[0]
    base = _scratch_base(agent)
    p = _safe_path(str(base), args["path"])
    try:
        return _read_text_safe(p, base, READ_MAX_BYTES)
    except FileNotFoundError:
        return f"ERROR: file does not exist: {args['path']}" + _in_other_area(
            agent, args["path"], "scratch"
        )
    except OSError as e:
        msg = _path_safety_error(args["path"], e)
        if msg is not None:
            return msg
        raise


async def _write_file(agent: Any, args: dict[str, Any]) -> str:
    return await asyncio.to_thread(_write_file_io, agent, args)


def _write_file_io(agent: Any, args: dict[str, Any]) -> str:
    base = _scratch_base(agent)
    p = _safe_path(str(base), args["path"])
    _make_parents(p, base)
    try:
        _write_text_safe(p, base, args["content"], "overwrite")
    except OSError as e:
        msg = _path_safety_error(args["path"], e)
        if msg is not None:
            return msg
        raise
    return f"wrote {len(args['content'])} chars to {args['path']}"


def _workspace_or_error(agent: Any) -> Path | str:
    if not getattr(agent, "workspace_dir", None):
        return "ERROR: workspace is not configured for this session"
    base = Path(agent.workspace_dir)
    _make_dirs(base)  # (never through a link: see _open_dir)
    return base


def _normalize_workspace_path(p: str) -> str:
    """Canonicalise a workspace-relative path so `./game.py`, `game.py`,
    and `dir/../game.py` all hash to the same key in `read_workspace_paths`."""
    return os.path.normpath(p)


@_workspace_paths("path")
async def _read_workspace(agent: Any, args: dict[str, Any]) -> str:
    def read_and_stamp(agent: Any, args: dict[str, Any]) -> tuple[str, bool, Any]:
        text, read = _read_workspace_io(agent, args)
        return text, read, _stamp_rel(agent, args["path"]) if read else None

    # Under the file's lock: the stamp is the version read, not one another
    # agent's write put there in between.
    text, read, stamp = await asyncio.to_thread(
        _under_file_lock, read_and_stamp, agent, args, args.get("path")
    )
    if read:
        # Record so write_workspace(mode='overwrite') can warn the agent
        # about read-then-overwrite (lost-update anti-pattern) even after a
        # compaction took the original tool_call out of agent.messages.
        # Normalised so `./foo` and `foo` are the same lookup key. Here, on
        # the agent's loop: its saves read this set.
        paths = getattr(agent, "read_workspace_paths", None)
        if paths is not None:
            paths.add(_normalize_workspace_path(args["path"]))
        _record_seen(agent, args["path"], stamp)
    return text


def _read_workspace_io(agent: Any, args: dict[str, Any]) -> tuple[str, bool]:
    """(what the agent sees, whether the file was read). The text comes
    after a line saying which version it is (bytes, lines, sha256, mtime);
    with `start_line` / `end_line`, only those lines."""
    if _own_area(agent, args["path"]) == "scratch":
        # (An absolute path into its scratch: read it there.)
        return _read_file_io(agent, args), False
    base = _workspace_or_error(agent)
    if isinstance(base, str):
        return base, False
    p = _safe_path(str(base), args["path"], "workspace")
    start, end = args.get("start_line"), args.get("end_line")
    ranged = start is not None or end is not None
    try:
        data, st = _read_bytes_safe(
            p, base, RANGE_MAX_BYTES if ranged else READ_MAX_BYTES
        )
    except FileNotFoundError:
        note = _in_other_area(agent, args["path"], "workspace")
        return f"ERROR: file does not exist in workspace: {args['path']}{note}", False
    except OSError as e:
        msg = _path_safety_error(f"workspace/{args['path']}", e)
        if msg is not None:
            if isinstance(e, _TooLargeError) and not ranged:
                msg += (
                    " Read part of it: `start_line` / `end_line` (find the lines "
                    "with `search_workspace`)."
                )
            return msg, False
        raise
    label = f"workspace/{args['path']}"
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return (
            f"ERROR: {label} isn't text ({len(data):,} bytes, sha256 "
            f"{_sha(data)[:16]}): `file_info` identifies it; look inside it with "
            "`exec_workspace` (or `view_image` for a picture)."
        ), True
    lines = text.splitlines(keepends=True)
    head = _identity(label, data, len(lines), st.st_mtime)
    if not ranged:
        return f"{head}\n{text}", True
    first = max(1, int(start or 1))
    last = min(len(lines), int(end or len(lines)))
    if first > last:
        return f"{head}\n(no lines {first}-{end or first}: it has {len(lines)})", True
    body = "".join(lines[first - 1 : last])
    if len(body) > READ_MAX_BYTES:
        body = body[:READ_MAX_BYTES] + "\n[... cut off: ask for fewer lines]"
    return f"{head} -- lines {first}-{last}:\n{body}", True


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _identity(label: str, data: bytes, lines: int, mtime: float) -> str:
    """Which version of a file this is, in one line."""
    when = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(mtime))
    return (
        f"[{label}: {len(data):,} bytes, {lines:,} lines, sha256 "
        f"{_sha(data)[:16]}, modified {when} UTC]"
    )


def _text_lines(data: bytes) -> int | None:
    """How many lines a file has (None: it isn't text)."""
    if b"\0" in data[:8192]:
        return None
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return len(text.splitlines())


async def _view_image(agent: Any, args: dict[str, Any]) -> str | ImageReply:
    return await asyncio.to_thread(_view_image_io, agent, args)


def _view_image_io(agent: Any, args: dict[str, Any]) -> str | ImageReply:
    """The picture at `path`, as a reply the model sees, or why not."""
    from taskgenie.llm import LLM

    model_of = getattr(agent, "_model_override", None)
    if not LLM.takes_pictures(model_of() if callable(model_of) else None):
        return (
            "ERROR: the model server doesn't take pictures (it refused one), so you "
            "can't look at images here. Check visual work another way -- the "
            "page's DOM and sizes, pixel colours read with Pillow -- and say in "
            "your report that a person should look at it."
        )
    path = args["path"]
    # An absolute path a snippet printed, in the agent's scratch: that area,
    # whatever `area` says (a live run's screenshots were refused as
    # "outside the workspace", twice, before the agent found area='scratch').
    area = _own_area(agent, path) or args.get("area") or "workspace"
    if area == "workspace":
        base = _workspace_or_error(agent)
        if isinstance(base, str):
            return base
    elif area == "scratch":
        base = _scratch_base(agent)
    else:
        return f"ERROR: area must be 'workspace' or 'scratch', not {area!r}"
    try:
        p = _safe_path(str(base), path, area)
    except ValueError as e:
        return f"ERROR: {e}"
    try:
        fd = _safe_open(p, base, os.O_RDONLY)
    except FileNotFoundError:
        return (
            f"ERROR: no such file in {area}: {path} -- paths are relative to the "
            f"{area}'s root (`list_workspace` lists the workspace; snippets of "
            "`exec_code` run in your scratch)."
        )
    except OSError as e:
        msg = _path_safety_error(f"{area}/{path}", e)
        if msg is not None:
            return msg
        raise
    try:
        size = os.fstat(fd).st_size
        if size > MAX_IMAGE_BYTES:
            return (
                f"ERROR: {path} is too large to view ({size // 1024} KB; the most is "
                f"{MAX_IMAGE_BYTES // (1024 * 1024)} MB) -- screenshot only the part "
                "you need (`clip=` or an element's `screenshot()`), use a smaller "
                "viewport, or save it as JPEG."
            )
        # No more than the limit, whatever the size said (a file still
        # being written grows).
        chunks: list[bytes] = []
        left = MAX_IMAGE_BYTES + 1
        while left > 0 and (chunk := os.read(fd, min(1 << 16, left))):
            chunks.append(chunk)
            left -= len(chunk)
    finally:
        os.close(fd)
    data = b"".join(chunks)
    if len(data) > MAX_IMAGE_BYTES:
        return f"ERROR: {path} is still growing past {MAX_IMAGE_BYTES // (1024 * 1024)} MB -- view it once it's written."
    info = image_info(data)
    if info is None:
        return (
            f"ERROR: {path} is not a picture this can show (PNG, JPEG, GIF or "
            "WebP) -- an SVG, HTML page or PDF: open it in the browser and "
            "screenshot it, then view the screenshot."
        )
    why = too_big(info)
    if why:
        return (
            f"ERROR: {path} can't be shown: {why}. Scale it down first (Pillow: "
            "`img.thumbnail((2048, 2048))`, then save it), or screenshot a smaller "
            "viewport."
        )
    size_text = f"{info.width}x{info.height}, " if info.width and info.height else ""
    return ImageReply(
        f"{area}/{path}: {info.kind}, {size_text}{max(1, len(data) // 1024)} KB "
        "(the picture follows).",
        data_url(info.mime, data),
    )


def _agent_read_workspace_paths(agent: Any) -> set[str]:
    """Paths this agent has read from workspace this run, as a normalised
    set. Source of truth is `agent.read_workspace_paths` (populated by
    `_read_workspace` on SUCCESSFUL reads only -- failed reads do NOT
    populate). This is a persistent set that survives Archivist
    compaction.

    Before round-three we also scanned `agent.messages` for read_workspace
    tool_calls; that union false-positived on FAILED reads (the message
    scan saw the tool_call but not whether the response was an ERROR),
    spuriously warning on fresh files.
    """
    explicit = getattr(agent, "read_workspace_paths", None)
    if explicit is None:
        return set()
    return {_normalize_workspace_path(p) for p in explicit}


@_workspace_paths("path")
async def _write_workspace(agent: Any, args: dict[str, Any]) -> str:
    def write(agent: Any, args: dict[str, Any]) -> tuple[str, Any, bool]:
        # (Adding to a file it hasn't seen doesn't show it the rest.)
        seen = args.get("mode") != "append" or _may_replace(agent, args["path"])
        done = ("wrote", "appended")
        return *_stamped(_write_workspace_io, done)(agent, args), seen

    result, stamp, seen = await asyncio.to_thread(
        _under_file_lock, write, agent, args, args.get("path")
    )
    _record_written(agent, args.get("path"), stamp, seen=seen)
    return result


def _stamped(
    fn: Callable[[Any, dict[str, Any]], str],
    done: str | tuple[str, ...],
    key: str = "path",
) -> Callable[[Any, dict[str, Any]], tuple[str, Any]]:
    """`fn`, then -- in the same call, under the file's lock -- the file's
    stamp if it went through (its reply starts with `done`)."""

    def run(agent: Any, args: dict[str, Any]) -> tuple[str, Any]:
        result = fn(agent, args)
        ok = result.startswith(done)
        return result, _stamp_rel(agent, args.get(key)) if ok else None

    return run


def _stamp(p: Path) -> tuple[int, int] | None:
    """A file's (modification time, size): metadata only."""
    try:
        st = os.stat(p, follow_symlinks=False)
    except OSError:
        return None
    return st.st_mtime_ns, st.st_size


def _seen_stamp(agent: Any, norm_path: str) -> tuple[int, int] | None:
    stamps = getattr(agent, "workspace_stamps", None)
    return stamps.get(norm_path) if isinstance(stamps, dict) else None


def _stamp_rel(agent: Any, rel: Any) -> tuple[int, int] | None:
    """The stamp of the workspace file at `rel` (in a thread)."""
    base = getattr(agent, "workspace_dir", None)
    if not base or not isinstance(rel, str):
        return None
    try:
        return _stamp(_safe_path(str(base), rel, "workspace"))
    except ValueError:
        return None


def _record_seen(agent: Any, rel: Any, stamp: tuple[int, int] | None) -> None:
    """Remember a workspace file as this agent last saw it (it read or wrote
    it). On the agent's loop: its state."""
    stamps = getattr(agent, "workspace_stamps", None)
    if stamp is not None and isinstance(stamps, dict) and isinstance(rel, str):
        stamps[_normalize_workspace_path(rel)] = stamp


def _record_written(
    agent: Any, rel: Any, stamp: tuple[int, int] | None, seen: bool = True
) -> None:
    """`_record_seen` for a write (not if there's more in the file than the
    agent has `seen`), which the workspace's history also notes: the file is
    this agent's (versions.py). (No stamp: it wasn't written.)"""
    if seen:
        _record_seen(agent, rel, stamp)
    versions = getattr(getattr(agent, "org", None), "versions", None)
    if stamp is not None and versions is not None and isinstance(rel, str):
        versions.note_write(agent, _normalize_workspace_path(rel))


def _written(content: str) -> str:
    """What a write put there: bytes (chars when they differ), and its sha."""
    data = content.encode("utf-8")
    chars = f" ({len(content):,} chars)" if len(content) != len(data) else ""
    return f"{len(data):,} bytes{chars}, sha256 {_sha(data)[:16]}"


def _unseen_version(agent: Any, p: Path, norm_path: str, rel: str) -> str | None:
    """Why replacing the file at `p` whole is refused: it exists, and this
    agent hasn't seen this version of it (None: it may)."""
    try:
        st = os.stat(p, follow_symlinks=False)
    except OSError:
        return None
    # Only an ordinary file: a link, a hardlink or a pipe there is refused by
    # the write itself, with what's wrong.
    if not stat.S_ISREG(st.st_mode) or st.st_nlink > 1:
        return None
    if (st.st_mtime_ns, st.st_size) == _seen_stamp(agent, norm_path):
        return None
    return (
        f"ERROR: refused -- workspace/{rel} exists and you haven't seen this "
        "version of it (you never read it, or someone changed it since you did), so "
        "replacing it whole could throw away their work. To change part of it, "
        "`edit_workspace`. To replace it whole, `read_workspace` (or `file_info`) it "
        "first, then overwrite."
    )


def _may_replace(agent: Any, rel: str) -> bool:
    """Whether the file at `rel` is new, or a version this agent has seen."""
    base = getattr(agent, "workspace_dir", None)
    if not base:
        return False
    try:
        p = _safe_path(str(base), rel, "workspace")
    except ValueError:
        return False
    return _unseen_version(agent, p, _normalize_workspace_path(rel), rel) is None


def _write_workspace_io(agent: Any, args: dict[str, Any]) -> str:
    logger.debug(f"write_workspace: {args['path']} ({len(args['content'])} chars)")
    base = _workspace_or_error(agent)
    if isinstance(base, str):
        return base
    p = _safe_path(str(base), args["path"], "workspace")
    _make_parents(p, base)
    content = args["content"]
    mode = args.get("mode", "create")
    norm_path = _normalize_workspace_path(args["path"])

    if mode == "create":
        try:
            _write_text_safe(p, base, content, "create")
        except FileExistsError:
            return (
                f"ERROR: workspace/{args['path']} already exists. "
                "Use `edit_workspace` to modify it surgically. If you genuinely "
                "want to discard the current contents (rare), retry with "
                "mode='overwrite'."
            )
        except OSError as e:
            msg = _path_safety_error(f"workspace/{args['path']}", e)
            if msg is not None:
                return msg
            raise
        return f"wrote (created) {_written(content)} to workspace/{args['path']}"

    if mode == "overwrite":
        # Only a version this agent has seen (read it, or wrote it, and
        # nobody changed it since): otherwise someone's work is lost --
        # a warning after the fact didn't save it (the agents' own review).
        refused = _unseen_version(agent, p, norm_path, args["path"])
        if refused:
            return refused
        try:
            _write_text_safe(p, base, content, "overwrite")
        except OSError as e:
            msg = _path_safety_error(f"workspace/{args['path']}", e)
            if msg is not None:
                return msg
            raise
        return f"wrote (overwrote) {_written(content)} to workspace/{args['path']}"

    if mode == "append":
        # Single os.write() of the encoded payload. POSIX guarantees this is
        # atomic for sizes <= PIPE_BUF (4096); above that, two concurrent
        # writers may interleave. We document the limit in the schema rather
        # than block large appends.
        try:
            _write_text_safe(p, base, content, "append")
        except OSError as e:
            msg = _path_safety_error(f"workspace/{args['path']}", e)
            if msg is not None:
                return msg
            raise
        now = _stamp(p)
        size = f"; the file is now {now[1]:,} bytes" if now else ""
        return (
            f"appended {len(content.encode('utf-8')):,} bytes to "
            f"workspace/{args['path']}{size}"
        )

    return f"ERROR: unknown mode {mode!r}; expected one of create / overwrite / append"


@_workspace_paths("path")
async def _edit_workspace(agent: Any, args: dict[str, Any]) -> str:
    result, stamp = await asyncio.to_thread(
        _under_file_lock,
        _stamped(_edit_workspace_io, "edited"),
        agent,
        args,
        args.get("path"),
    )
    _record_written(agent, args.get("path"), stamp)
    return result


def _edit_workspace_io(agent: Any, args: dict[str, Any]) -> str:
    base = _workspace_or_error(agent)
    if isinstance(base, str):
        return base
    return _edit_once(
        base,
        args,
        area="workspace",
        shown=f"workspace/{args['path']}",
        missing="Use `write_workspace(mode='create')` for a new file.",
        elsewhere=lambda: _in_other_area(agent, args["path"], "workspace"),
        stale=(
            "The file may have been modified by another agent since you last read it -- "
            "re-read the file and retry with the actual current text."
        ),
    )


async def _edit_file(agent: Any, args: dict[str, Any]) -> str:
    return await asyncio.to_thread(_edit_file_io, agent, args)


def _edit_file_io(agent: Any, args: dict[str, Any]) -> str:
    return _edit_once(
        _scratch_base(agent),
        args,
        area="scratch",
        shown=args["path"],
        missing="Use `write_file` for a new file.",
        elsewhere=lambda: _in_other_area(agent, args["path"], "scratch"),
        stale="Re-read it (`read_file`) and retry with its actual current text.",
    )


def _edit_once(
    base: Path,
    args: dict[str, Any],
    *,
    area: str,
    shown: str,
    missing: str,
    stale: str,
    elsewhere: Callable[[], str] = lambda: "",
) -> str:
    """Replace the one occurrence of old_text in a file under `base` with
    new_text."""
    p = _safe_path(str(base), args["path"], area)
    try:
        # Capped like a read: an edit held the whole file (twice) in the
        # process every session shares.
        current = _read_text_safe(p, base, READ_MAX_BYTES)
    except FileNotFoundError:
        # (`elsewhere` only now: it opens a file in the other folder.)
        return f"ERROR: {shown} does not exist. {missing}{elsewhere()}"
    except OSError as e:
        msg = _path_safety_error(shown, e)
        if msg is not None:
            return msg
        raise
    old = args["old_text"]
    new = args["new_text"]
    count = current.count(old)
    if count == 0 and "\r\n" in current and "\n" in old and "\r\n" not in old:
        # A file with Windows line endings: the model writes old_text with
        # plain ones, which never matched more than one line.
        old = old.replace("\n", "\r\n")
        new = new.replace("\r\n", "\n").replace("\n", "\r\n")
        count = current.count(old)
    if "\r\n" in current and current.count("\n") == current.count("\r\n"):
        # (All its lines end that way: so do the new ones.)
        new = new.replace("\r\n", "\n").replace("\n", "\r\n")
    if count == 0:
        return f"ERROR: old_text not found in {shown}. {stale}"
    if count > 1:
        return (
            f"ERROR: old_text appears {count} times in {shown}; "
            "the edit is ambiguous. Include more surrounding context in old_text so "
            "it matches exactly once."
        )
    updated = current.replace(old, new, 1)
    # Replaced whole, never through a link (see replace_safe): a reader (or a
    # crash) never sees half an edit. Its mode stays (an executable script
    # stays executable).
    try:
        mode = stat.S_IMODE(os.lstat(p).st_mode)
    except OSError:
        mode = None
    replace_safe(p, base, updated.encode("utf-8"), mode)
    now = _stamp(p)
    size = f"; the file is now {now[1]:,} bytes" if now else ""
    return f"edited {shown} ({len(old)} chars -> {len(new)} chars){size}"


def _zip_time(mtime: float) -> tuple[int, int, int, int, int, int]:
    """A file's time as a zip entry can hold it: 1980 to 2107 (a file dated
    2200 -- `touch -d`, an archive's bogus dates -- broke the export)."""
    try:
        t = time.localtime(mtime)[:6]
    except (OverflowError, OSError, ValueError):
        t = (2107, 12, 31, 23, 59, 58)
    return min(max(t, (1980, 1, 1, 0, 0, 0)), (2107, 12, 31, 23, 59, 58))


def is_link(path: Path | str) -> bool:
    """A symlink. An entry that can't be inspected counts as one (don't
    follow it)."""
    try:
        return stat.S_ISLNK(os.lstat(path).st_mode)
    except OSError:
        return True


def walk_files(
    base: Path,
    skip_dirs: frozenset[str] = frozenset(),
    skipped: list[str] | None = None,
) -> Iterator[Path]:
    """Every entry under `base` that isn't a directory, sorted, without
    descending into linked directories (a link to a file is yielded --
    callers that open files go through _safe_open, which refuses it) or
    folders named in `skip_dirs` (listed in `skipped`, if given, with a
    trailing /). os.fwalk: through folder handles, so a folder swapped for
    a link while it walks isn't followed either."""
    for root, dirs, files, _fd in os.fwalk(base, follow_symlinks=False):
        here = Path(root)
        keep = []
        for d in sorted(dirs):
            if is_link(here / d):
                continue
            if d in skip_dirs:
                if skipped is not None:
                    skipped.append(
                        _shown_name(f"{(here / d).relative_to(base).as_posix()}/")
                    )
                continue
            keep.append(d)
        dirs[:] = keep
        for name in sorted(files):
            yield here / name


@_workspace_paths("path")
async def _list_workspace(agent: Any, args: dict[str, Any]) -> str:
    base = _workspace_or_error(agent)
    if isinstance(base, str):
        return base
    folder = _workspace_folder(base, args.get("path"))
    if isinstance(folder, str):
        return folder
    depth = args.get("depth")
    depth = max(1, int(depth)) if depth is not None else None
    # In a thread: a workspace with tens of thousands of files (say after
    # an `npm install` in it) takes seconds to walk.
    return await _unless_paused(
        agent,
        "listing",
        lambda stopped: _workspace_listing(base, folder, depth, stopped),
    )


def _workspace_folder(base: Path, rel: Any) -> Path | str:
    """The folder `rel` names inside the workspace (the root if none), never
    through a link; or why not."""
    rel = str(rel or "").strip().strip("/")
    if rel in ("", "."):
        return base
    try:
        folder = _safe_path(str(base), rel, "workspace")
    except ValueError as e:
        return f"ERROR: {e}"
    node = base
    for part in folder.relative_to(base).parts:
        node = node / part
        if not os.path.lexists(node):
            break  # (missing: said below; is_link counts it as a link)
        if is_link(node):
            return f"ERROR: workspace/{rel} goes through a link: not followed"
    if not folder.is_dir():
        return (
            f"ERROR: no folder workspace/{rel} (`list_workspace` without a path shows "
            "the top)"
        )
    return folder


def _versions_or_error(agent: Any) -> Any:
    versions = getattr(getattr(agent, "org", None), "versions", None)
    if versions is None:
        return (
            "ERROR: the workspace has no history in this session (git isn't "
            "available, or TASKGENIE_WORKSPACE_VERSIONS is off)."
        )
    return versions


def _rel_or_error(agent: Any, rel: Any) -> str:
    """A workspace path as git names it ('' for everything); raises
    ValueError for one outside the workspace."""
    rel = str(rel or "").strip().strip("/")
    if not rel or rel == ".":
        return ""
    base = Path(agent.workspace_dir)
    return (
        _safe_path(str(base), rel, "workspace").relative_to(base.resolve()).as_posix()
    )


@_workspace_paths("path")
async def _workspace_history(agent: Any, args: dict[str, Any]) -> str:
    versions = _versions_or_error(agent)
    if isinstance(versions, str):
        return versions
    try:
        rel = _rel_or_error(agent, args.get("path"))
        none = "No commits yet" + (f" touching {rel}" if rel else "") + "."
        return await _unless_paused(
            agent,
            "look at the history",
            lambda stopped: (
                versions.warning()
                + versions.not_kept(rel)
                + (
                    versions.history(rel, args.get("limit") or 20, stopped=stopped)
                    or none
                )
            ),
        )
    except (ValueError, RuntimeError) as e:
        return f"ERROR: {e}"


@_workspace_paths("path")
async def _workspace_diff(agent: Any, args: dict[str, Any]) -> str:
    versions = _versions_or_error(agent)
    if isinstance(versions, str):
        return versions
    try:
        rel = _rel_or_error(agent, args.get("path"))
        since, until = str(args.get("since") or ""), str(args.get("until") or "")
        stat = bool(args.get("stat"))
        return await _unless_paused(
            agent,
            "diff",
            lambda stopped: versions.diff(rel, since, until, stat, stopped=stopped),
        )
    except (ValueError, RuntimeError) as e:
        return f"ERROR: {e}"


@_workspace_paths("path")
async def _restore_workspace(agent: Any, args: dict[str, Any]) -> str:
    versions = _versions_or_error(agent)
    if isinstance(versions, str):
        return versions
    try:
        rel = _rel_or_error(agent, args.get("path"))
    except ValueError as e:
        return f"ERROR: {e}"
    if not rel:
        return "ERROR: name the file to restore (`path`)"
    commit = str(args.get("commit") or "")

    def restore(agent: Any, _args: dict[str, Any]) -> tuple[str, Any]:
        try:
            data, executable = versions.show(commit, rel)
        except (ValueError, RuntimeError) as e:
            return f"ERROR: {e}\n{versions.not_kept(rel)}".rstrip(), None
        # The file as it is now goes into the history first (each change
        # under whoever made it): nothing lost.
        versions.commit_changes()
        base = Path(agent.workspace_dir)
        p = _safe_path(str(base), rel, "workspace")
        if os.path.lexists(p) and not versions.keeps(rel):
            return (
                f"ERROR: refused -- workspace/{rel} as it is now can't be committed, "
                "and restoring over it would lose it. Copy it somewhere else first, "
                f"delete it, then restore.\n{versions.not_kept(rel)}"
            ).rstrip(), None
        _make_parents(p, base)
        try:
            replace_safe(p, base, data, 0o755 if executable else None)
        except OSError as e:
            return _path_safety_error(f"workspace/{rel}", e) or f"ERROR: {e}", None
        return (
            f"restored workspace/{rel} as it was at {commit}: {len(data):,} bytes, "
            f"sha256 {_sha(data)[:16]}"
        ), _stamp_rel(agent, rel)

    result, stamp = await asyncio.to_thread(_under_file_lock, restore, agent, args, rel)
    _record_written(agent, rel, stamp)
    return result


# search_workspace: the most lines it shows, a file it leaves out past this
# size (unless it's the `path`), and how many of those it names.
_SEARCH_MAX_MATCHES = 300
_SEARCH_MAX_FILE = 8 * 1024 * 1024
_SEARCH_NAMED = 10
# A big file is matched this much at a time.
_SEARCH_PIECE = 4 * 1024 * 1024


@_workspace_paths("path")
async def _search_workspace(agent: Any, args: dict[str, Any]) -> str:
    base = _workspace_or_error(agent)
    if isinstance(base, str):
        return base
    pattern = str(args.get("pattern") or "")
    if not pattern:
        return "ERROR: give a pattern to search for"
    flags = re.IGNORECASE if args.get("ignore_case") else 0
    regex = bool(args.get("regex"))
    try:
        rx = re.compile(pattern if regex else re.escape(pattern), flags)
    except re.error as e:
        return f"ERROR: bad regex ({e}): fix it, or search plain text (regex: false)"
    if any("\n" in text for texts in _needed(rx.pattern, flags) for text in texts):
        return (
            "ERROR: the pattern has a line break, and lines are matched one at a "
            "time: it can't be found. Search for one line of it, then `read_workspace` "
            "around that line."
        )
    limit = max(1, min(int(args.get("max_matches") or 50), _SEARCH_MAX_MATCHES))
    where = str(args.get("path") or "").strip().strip("/")
    return await _unless_paused(
        agent,
        "search",
        lambda stopped: _search_io(base, where, rx, limit, stopped, regex),
    )


# A pause lets a search or listing that's nearly done finish.
_PAUSE_GRACE_SECONDS = 2.0


async def _unless_paused(
    agent: Any, what: str, run: Callable[[Callable[[], bool]], str]
) -> str:
    """`run(stopped)` in a thread, given up when the agent's session is
    paused (a search of a big project took minutes, and the pause waited for
    it) or its run ends. Only for what changes nothing: the agent is told to
    call it again."""
    began = time.monotonic()
    over = threading.Event()
    holding = getattr(agent, "_holding_here", None)

    def stopped() -> bool:
        return over.is_set() or (
            holding is not None
            and holding()
            and time.monotonic() - began > _PAUSE_GRACE_SECONDS
        )

    try:
        return await asyncio.to_thread(run, stopped)
    except wsindex.StoppedError:
        return (
            f"[paused] The session was paused during this {what}, so it was stopped "
            "part-way and has no result. Nothing was changed: make the same call again."
        )
    finally:
        over.set()  # (cancelled: the thread stops too)


def _needed(pattern: str, flags: int) -> list[list[str]]:
    """What every line `pattern` (a regex) matches has in it: one text of
    each of these lists ([]: there's no telling)."""
    # (Their names are made as they're imported, and pylint can't see them.)
    # pylint: disable=no-member
    from re import _constants as ops  # type: ignore[attr-defined]
    from re import _parser  # type: ignore[attr-defined]

    def needed(items: Any) -> list[list[str]]:
        options: list[list[str]] = []
        run = ""
        for op, value in items:
            if op is ops.LITERAL:
                run += chr(value)
                continue
            if run:
                options.append([run])
                run = ""
            if op is ops.SUBPATTERN and not value[1] and not value[2]:
                options += needed(value[3])
            elif op is ops.BRANCH:
                each = [_rarest(needed(branch)) for branch in value[1]]
                if all(each):
                    options.append([text for one in each for text in one or []])
            elif op in (ops.MAX_REPEAT, ops.MIN_REPEAT) and value[0] >= 1:
                options += needed(value[2])
        if run:
            options.append([run])
        return options

    try:
        return needed(_parser.parse(pattern, flags))
    except (re.error, RecursionError):
        return []


def _rarest(options: list[list[str]]) -> list[str] | None:
    """Of `_needed`'s lists, the one likely to rule out most: the longest."""
    return max(options, key=lambda o: min(map(len, o)), default=None)


def _may_match(rx: re.Pattern[str]) -> Callable[[bytes], bool]:
    """Whether a file's bytes can have a line `rx` matches at all: most files
    are ruled out by looking for a text it needs, at memory speed."""
    fold = bool(rx.flags & re.IGNORECASE)
    texts = _rarest(_needed(rx.pattern, rx.flags & re.IGNORECASE))
    # (U+FFFD stands for bytes that aren't UTF-8: not found as its own. And
    # beyond ASCII, upper and lower case aren't a matter of bytes.)
    if not texts or any("\ufffd" in t or (fold and not t.isascii()) for t in texts):
        return lambda data: True
    needles = [
        (t.lower() if fold else t).encode("utf-8", "surrogatepass") for t in texts
    ]

    def may(data: bytes) -> bool:
        if fold and not data.isascii():
            return True
        there = data.lower() if fold else data
        return any(n in there for n in needles)

    return may


def _pieces(data: bytes) -> Iterator[bytes]:
    """`data` in pieces of whole lines."""
    start = 0
    while start < len(data):
        end = data.find(b"\n", start + _SEARCH_PIECE) + 1 or len(data)
        yield data[start:end]
        start = end


# How many of a file's lines match, and the first of them.
_Matches = tuple[int, list[str]]


def _search_io(
    base: Path,
    where: str,
    rx: re.Pattern[str],
    limit: int,
    stopped: Callable[[], bool] = lambda: False,
    regex: bool = True,
) -> str:
    """Search `where` for `rx`. A `regex` is matched in a process of its own,
    fed from this thread (matcher.py: one can take forever, and stops all of
    TaskGenie while it does); plain text in the threads that read the files."""
    may = _may_match(rx)
    skipped: list[tuple[str, str]] = []
    found: list[_Matches]
    at = ""

    def check() -> None:
        if stopped():
            raise wsindex.StoppedError

    with matcher.Apart(rx, limit, check) as apart:

        def match(files: list[tuple[str, bytes]]) -> list[_Matches | None]:
            nonlocal at
            texts = [(rel, text) for rel, data in files for text in _pieces(data)]
            each = [text for _rel, text in texts]
            find = (
                apart.find(each)
                if regex
                else (matcher.find(rx, limit, x) for x in each)
            )
            got: dict[str, tuple[int, list[str], int]] = {}
            for rel, _text in texts:
                check()
                at = rel
                n, some, lines = next(find)
                total, rows, before = got.get(rel, (0, [], 0))
                room = limit - len(rows)
                rows += [f"{rel}:{before + k}: {line}" for k, line in some[:room]]
                got[rel] = total + n, rows, before + lines
            return [
                got[rel][:2] if rel in got and got[rel][0] else None for rel, _ in files
            ]

        def look(rel: str, data: bytes) -> Any:
            if not may(data):
                return None
            return (rel, data) if regex else match([(rel, data)])[0]

        try:
            if where and _is_workspace_file(base, where):
                one = _search_one(base, where, may, match)
                if isinstance(one, str):
                    return one
                found = one
            else:
                target = _workspace_folder(base, where)
                if isinstance(target, str):
                    return target
                root = base if target == base else base.resolve()
                found = wsindex.search(
                    base,
                    wsindex.snapshot(base, target.relative_to(root).parts, stopped),
                    look,
                    stopped,
                    then=match if regex else (lambda got: got),
                    skipped=skipped,
                )
        except matcher.TooCostlyError as e:
            return (
                f"ERROR: the search {e} and was stopped, in {_shown_name(at)}: this "
                "regex tries too many combinations. Drop a "
                "leading `.*`, write `[^;]*` or `.{0,100}` for `.*`, take one of two "
                "nested repeats out (`(a+)+`), or search a plain text the line has "
                "(regex: false); a narrower `path` helps too."
            )
    left = ""
    if skipped:
        some = [f"{_shown_name(rel)} ({why})" for rel, why in skipped[:_SEARCH_NAMED]]
        if len(skipped) > len(some):
            some.append(f"{len(skipped) - len(some):,} more")
        left = f"\nNot searched: {', '.join(some)}."
    if not found:
        return (
            f"No matches for {rx.pattern!r}"
            + (f" in {where}" if where else "")
            + f".{left}"
        )
    total = sum(n for n, _lines in found)
    shown_lines = [line for _n, lines in found for line in lines][:limit]
    head = f"{total:,} matching line(s) in {len(found):,} file(s)"
    if total > len(shown_lines):
        head += f" (the first {len(shown_lines)}; narrow `path` or the pattern for the rest)"
    return head + ":\n" + "\n".join(shown_lines) + left


def _search_one(
    base: Path,
    where: str,
    may: Callable[[bytes], bool],
    match: Callable[[list[tuple[str, bytes]]], list[_Matches | None]],
) -> list[_Matches] | str:
    """Search the one file at `where`; or why it can't be."""
    p = _safe_path(str(base), where, "workspace")
    try:
        data, _st = _read_bytes_safe(p, base, RANGE_MAX_BYTES)
    except _TooLargeError as e:
        return (
            f"ERROR: workspace/{where} is too large to search here ({e.strerror}; the "
            f"most is {RANGE_MAX_BYTES // (1024 * 1024)} MB): grep it in a snippet "
            "(exec_workspace; if you lead a team, a worker's)."
        )
    except OSError as e:
        return _path_safety_error(f"workspace/{where}", e) or f"ERROR: {where}: {e}"
    if b"\0" in data[:8192]:
        return (
            f"ERROR: workspace/{where} isn't text: not searched. Look inside it with a "
            "snippet (`strings`, Python)."
        )
    rel = p.relative_to(base.resolve()).as_posix()
    return [one for one in match([(rel, data)]) if one] if may(data) else []


def _is_workspace_file(base: Path, rel: str) -> bool:
    try:
        p = _safe_path(str(base), rel, "workspace")
    except ValueError:
        return False
    return p.is_file() and not is_link(p)


# file_info: the most paths per call, and files listed per folder.
_INFO_MAX_PATHS = 50
_INFO_DIR_FILES = 200


@_workspace_paths("paths")
async def _file_info(agent: Any, args: dict[str, Any]) -> str:
    base = _workspace_or_error(agent)
    if isinstance(base, str):
        return base
    paths = [str(x) for x in (args.get("paths") or []) if str(x).strip()]
    if not paths:
        return "ERROR: give the files or folders to identify (`paths`)"
    if len(paths) > _INFO_MAX_PATHS:
        return f"ERROR: at most {_INFO_MAX_PATHS} paths per call"
    seen: list[tuple[str, tuple[int, int]]] = []
    text = await _unless_paused(
        agent, "file_info", lambda stopped: _file_info_io(base, paths, seen, stopped)
    )
    # Seen: an overwrite of that exact version is allowed (see _unseen_version).
    for rel, stamp in seen:
        _record_seen(agent, rel, stamp)
    return text


def _file_info_io(
    base: Path,
    paths: list[str],
    seen: list[tuple[str, tuple[int, int]]],
    stopped: Callable[[], bool] = lambda: False,
) -> str:
    """What `paths` are; the version of each file goes into `seen`."""
    out: list[str] = []
    for rel in paths:
        rel = rel.strip().strip("/")
        try:
            p = _safe_path(str(base), rel, "workspace")
        except ValueError as e:
            out.append(f"{rel}: ERROR: {e}")
            continue
        if p.is_dir() and not is_link(p):
            out.append(_folder_info(base, rel, stopped))
            continue
        md5 = hashlib.md5(usedforsecurity=False)
        try:
            digest, size, st, data = _digest_file(p, base, stopped, md5)
        except FileNotFoundError:
            out.append(f"{rel}: no such file or folder")
            continue
        except OSError as e:
            out.append(f"{rel}: {_path_safety_error(rel, e) or e}")
            continue
        lines = _text_lines(data) if data is not None else None
        what = "too big to count its lines" if data is None else "binary"
        when = time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(st.st_mtime))
        out.append(
            f"{rel}: {size:,} bytes, "
            + (f"{lines:,} lines" if lines is not None else what)
            + f", md5 {md5.hexdigest()}, sha256 {digest}, modified {when} UTC"
        )
        seen.append((rel, (st.st_mtime_ns, st.st_size)))
    return "\n".join(out)


def _digest_file(
    p: Path, base: Path, stopped: Callable[[], bool], *also: Any
) -> tuple[str, int, os.stat_result, bytes | None]:
    """A file's sha256 (`also`: more digests to feed), its size, its stat as
    opened, and its bytes (None past RANGE_MAX_BYTES: of any size, it's read a
    piece at a time)."""
    sha = hashlib.sha256()
    size = 0
    kept: list[bytes] = []
    fd = _safe_open(p, base, os.O_RDONLY)
    try:
        st = os.fstat(fd)
        while chunk := os.read(fd, 1 << 20):
            if stopped():
                raise wsindex.StoppedError
            size += len(chunk)
            for digest in (sha, *also):
                digest.update(chunk)
            if size <= RANGE_MAX_BYTES:
                kept.append(chunk)
            else:
                kept.clear()
    finally:
        os.close(fd)
    data = b"".join(kept) if size <= RANGE_MAX_BYTES else None
    return sha.hexdigest(), size, st, data


def _folder_info(base: Path, rel: str, stopped: Callable[[], bool]) -> str:
    """Every file in a folder with its sha256, and one digest of them all
    (paths and contents): the same digest means the same tree -- but for the
    files it names as not in it."""
    folder = _workspace_folder(base, rel)
    if isinstance(folder, str):
        return f"{rel}/: {folder}"
    tree = hashlib.sha256()
    rows: list[str] = []
    out: list[str] = []
    count = total = 0
    for p in walk_files(folder, skip_dirs=_UNLISTED_DIRS):
        if stopped():
            raise wsindex.StoppedError
        sub = p.relative_to(folder).as_posix()
        try:
            digest, size, _st, _data = _digest_file(p, base, stopped)
        except OSError as e:
            out.append(f"{_shown_name(sub)} ({_not_read(e)})")
            continue
        tree.update(f"{sub}\0{digest}\n".encode("utf-8", "surrogateescape"))
        count += 1
        total += size
        if len(rows) < _INFO_DIR_FILES:
            rows.append(f"  {_shown_name(sub)}  {size:,} bytes  sha256 {digest[:16]}")
    more = f"\n  ... and {count - len(rows):,} more" if count > len(rows) else ""
    named = ", ".join(out[:_SEARCH_NAMED])
    if len(out) > _SEARCH_NAMED:
        named += f", {len(out) - _SEARCH_NAMED:,} more"
    return (
        f"{rel or '.'}/: {count:,} files, {total:,} bytes, tree sha256 "
        f"{tree.hexdigest()} (dependency and cache folders left out)\n"
        + (f"  NOT READ, so not in that digest: {named}\n" if out else "")
        + "\n".join(rows)
        + more
    )


def _not_read(e: OSError) -> str:
    """Why a file couldn't be opened, in a word or two."""
    if e.errno == errno.EMLINK:
        return "a hard link"
    if e.errno == errno.ELOOP:
        return "a link"
    return "not a file" if e.errno in (errno.EINVAL, errno.ENXIO) else e.strerror


# Dependency, VCS and cache directories: named in a listing, not walked
# (one node_modules is tens of thousands of entries nobody needs listed).
_UNLISTED_DIRS = frozenset(
    {
        "node_modules",
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        ".next",
        ".gradle",
    }
)
# TaskGenie's temp files (replace_safe): left only by a kill mid-write.
_TEMP_SUFFIXES = (".tg-edit-tmp", ".tg-tmp")
# Most files a listing shows; the rest are counted. Per directory too, so
# one folder of thousands (data, generated files) can't hide the others.
_LIST_MAX_FILES = 2000
_LIST_DIR_FILES = 200


def _workspace_listing(
    base: Path,
    start: Path | None = None,
    depth: int | None = None,
    stopped: Callable[[], bool] = lambda: False,
) -> str:
    """The files under `start` (the workspace root by default); with
    `depth`, folders deeper than that many levels below it are summed up
    (their file count and size) instead of listed."""
    start = start or base
    below = start.relative_to(base if start == base else base.resolve()).parts
    entries: list[tuple[str, str]] = []  # (relative_path, annotation)
    # Links are shown, not followed: a planted one is visible rather than
    # blending in as a file, and can't confirm its target is readable.
    symlinks: list[tuple[str, str]] = []
    skipped_dirs: list[str] = []
    folded: dict[str, list[int]] = {}  # a folder past `depth` -> [files, bytes]
    more = 0
    for parts, here in wsindex.snapshot(base, below, stopped).walk():
        level = len(parts) - len(below)
        for name, (to_folder, target) in sorted(here.links.items()):
            note = "(linked directory, not followed)" if to_folder else f"→ {target}"
            symlinks.append((str(Path(*parts, name)), note))
        skipped_dirs.extend(str(Path(*parts, d)) for d in sorted(here.skipped))
        if depth is not None and level >= depth:
            if here.files:
                key = str(Path(*parts[: len(below) + depth]))
                counts = folded.setdefault(key, [0, 0])
                counts[0] += len(here.files)
                counts[1] += sum(st.size for st in here.files.values())
            continue
        in_dir = dir_more = 0
        for name, st in sorted(here.files.items()):
            if len(entries) >= _LIST_MAX_FILES:
                more += 1
            elif in_dir >= _LIST_DIR_FILES:
                dir_more += 1
            else:
                in_dir += 1
                entries.append((str(Path(*parts, name)), f"{st.size} bytes"))
        if dir_more:
            where = str(Path(*parts)) if parts else "."
            entries.append((f"{where}{os.sep}...", f"and {dir_more:,} more files here"))
    for folder, (count, size) in folded.items():
        entries.append((f"{folder}{os.sep}", f"{count:,} files, {size:,} bytes"))
    entries.sort()
    if not entries and not symlinks and not skipped_dirs:
        return "(workspace is empty)" if start == base else "(this folder is empty)"
    lines = [f"workspace root: {base}"]
    if start != base:
        lines.append(f"listing: {start.relative_to(base)}{os.sep}")
    for rel_str, annot in entries:
        lines.append(f"  {rel_str}  ({annot})")
    if more:
        lines.append(
            f"  ... and {more:,} more files (list one folder with `path`, or fewer levels with `depth`)"
        )
    if skipped_dirs:
        lines.append("")
        lines.append("not listed (dependencies, version control, caches):")
        lines.extend(f"  {d}/" for d in skipped_dirs)
    if symlinks:
        lines.append("")
        lines.append("symlinks (not opened by read/write tools):")
        for rel_str, annot in symlinks:
            lines.append(f"  {rel_str}  {annot}")
    return "\n".join(lines)


# Not in an export: what a project reinstalls or rebuilds (an
# `npm install` alone pushed exports past the limit). Version control stays.
_NOT_EXPORTED_DIRS = _UNLISTED_DIRS - {".git", ".hg", ".svn"}
SKIPPED_NOTE = "TASKGENIE_SKIPPED.txt"


class ExportTooLarge(ValueError):
    """An export past its size limit (the web UI's 413: nothing else is)."""


def _shown_name(name: str) -> str:
    """A file name as text that can be written anywhere: one that isn't
    UTF-8 (agents' code made it -- an unzipped latin-1 archive) has its bad
    bytes as U+FFFD. (As it was, a zip couldn't hold it -- the whole export
    failed -- and the web UI froze on it.)"""
    return name.encode("utf-8", "surrogateescape").decode("utf-8", "replace")


RELEASE_DIR = "release"


def release_files(base: Path) -> bool:
    """Whether `base/release/` (the folder the CEO delivers into) is a real
    folder, not a link, with at least one file in it."""
    folder = base / RELEASE_DIR
    if is_link(folder) or not folder.is_dir():
        return False
    return next(walk_files(folder), None) is not None


# Already compressed: stored in a zip as they are (deflating them again is
# slow -- a release of audio or video is gigabytes -- and saves nothing).
_STORED_EXTS = frozenset({
    ".zip", ".gz", ".tgz", ".bz2", ".xz", ".zst", ".7z", ".rar", ".jar", ".whl",
    ".apk", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".avif", ".heic", ".mp3",
    ".m4a", ".aac", ".ogg", ".opus", ".flac", ".mp4", ".m4v", ".mov", ".mkv",
    ".webm", ".avi", ".woff", ".woff2", ".pdf", ".docx", ".xlsx", ".pptx",
})  # fmt: skip


def zip_workspace(
    base: Path, limit: int | None, out: IO[bytes], only: str | None = None
) -> None:
    """The project dir (or its folder `only`, e.g. release/: still opened
    from the project dir, through no link) as a zip, written to `out`, without following links
    out of it. Each file is opened like an agent's read (`_safe_open`): a
    link, hardlink or pipe -- or a file swapped for a link after the walk
    saw it -- is left out, never followed or waited on; so are dependency
    and cache folders (node_modules, .venv...). What was left out is listed
    in the zip (TASKGENIE_SKIPPED.txt). Raises FileNotFoundError if it
    doesn't exist, ExportTooLarge past `limit` bytes of files (None: no
    limit). `out` may be unseekable (a response being streamed)."""
    if not base.exists():
        raise FileNotFoundError("the project directory doesn't exist yet")
    root = base / only if only else base
    if only and (is_link(root) or not root.is_dir()):
        raise FileNotFoundError(f"there is no {only}/ folder")
    total = 0
    skipped: list[str] = []
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for full in walk_files(root, skip_dirs=_NOT_EXPORTED_DIRS, skipped=skipped):
            rel = full.relative_to(root).as_posix()
            # Links aren't followed out of the workspace.
            if full.name.endswith((".tg-edit-tmp", ".tg-tmp")):
                continue
            if is_link(full):
                skipped.append(f"{_shown_name(rel)}  (a link)")
                continue
            try:
                fd = _safe_open(full, base, os.O_RDONLY)
            except OSError as e:
                # A hardlink, a pipe -- or gone meanwhile.
                skipped.append(f"{_shown_name(rel)}  ({e.strerror or e})")
                continue
            try:
                st = os.fstat(fd)
                total += st.st_size
                if limit is not None and total > limit:
                    raise ExportTooLarge(
                        f"the project is over {limit // (1024 * 1024)} MB"
                    )
                info = zipfile.ZipInfo(
                    _shown_name((Path(root.name) / full.relative_to(root)).as_posix()),
                    date_time=_zip_time(st.st_mtime),
                )
                info.compress_type = (
                    zipfile.ZIP_STORED
                    if full.suffix.lower() in _STORED_EXTS
                    else zipfile.ZIP_DEFLATED
                )
                # Its size up front: past 2 GB the entry needs zip64, which
                # zipfile decides from this when it opens it.
                info.file_size = st.st_size
                info.external_attr = (st.st_mode & 0xFFFF) << 16
                with zf.open(info, "w") as dst:
                    # At most its size when opened: a file still being
                    # written (a snippet's log) can't run past the limit.
                    left = st.st_size
                    while left > 0 and (chunk := os.read(fd, min(left, 1 << 20))):
                        dst.write(chunk)
                        left -= len(chunk)
            finally:
                os.close(fd)
        if skipped:
            zf.writestr(
                f"{root.name}/{SKIPPED_NOTE}",
                "Left out of this export by TaskGenie:\n\n"
                + "\n".join(f"- {s}" for s in skipped)
                + "\n",
            )


def _stream_copy(src_fd: int, dst_fd: int) -> int:
    """Stream-copy bytes from src_fd to dst_fd in 64KB chunks. Returns the
    total bytes copied. Caller is responsible for closing both fds."""
    total = 0
    while True:
        chunk = os.read(src_fd, 1 << 16)
        if not chunk:
            break
        view = memoryview(chunk)
        while view:
            n = os.write(dst_fd, view)
            view = view[n:]
        total += len(chunk)
    return total


@_workspace_paths("workspace_path")
async def _copy_to_workspace(agent: Any, args: dict[str, Any]) -> str:
    result, stamp = await asyncio.to_thread(
        _under_file_lock,
        _stamped(_copy_to_workspace_io, "copied", "workspace_path"),
        agent,
        args,
        args.get("workspace_path"),
    )
    _record_written(agent, args.get("workspace_path"), stamp)
    return result


# Workspace writes to one file happen one at a time: two edits read, change
# and replace a file -- run together, one would overwrite the other's
# change and both report success. Striped (a fixed set of locks by path),
# so the locks don't grow with the number of files.
_FILE_LOCKS = tuple(threading.Lock() for _ in range(64))


def _under_file_lock(
    fn: Callable[[Any, dict[str, Any]], _T],
    agent: Any,
    args: dict[str, Any],
    rel: Any,
) -> _T:
    base = str(getattr(agent, "workspace_dir", "") or "")
    # Case folded: the projects folder is often a case-insensitive disk
    # (Windows, macOS) mounted in, where App.py and app.py are one file --
    # two locks for it lost an edit. (Elsewhere they only share a lock.)
    key = os.path.abspath(os.path.join(base, str(rel or ""))).casefold()
    with _FILE_LOCKS[hash(key) % len(_FILE_LOCKS)]:
        return fn(agent, args)


def _copy_to_workspace_io(agent: Any, args: dict[str, Any]) -> str:
    scratch_rel = args["scratch_path"]
    workspace_rel = args["workspace_path"]
    mode = args.get("mode", "create")
    if mode not in ("create", "overwrite"):
        return (
            f"ERROR: unknown mode {mode!r}; copy_to_workspace expects "
            "'create' or 'overwrite'"
        )

    scratch_base = Path(agent.scratch_dir)
    src = _safe_path(str(scratch_base), scratch_rel)
    ws_base = _workspace_or_error(agent)
    if isinstance(ws_base, str):
        return ws_base
    dst = _safe_path(str(ws_base), workspace_rel, "workspace")
    _make_parents(dst, ws_base)

    # As write_workspace: replacing a file whole only at a version this
    # agent has seen.
    norm_dst = _normalize_workspace_path(workspace_rel)
    if mode == "overwrite":
        refused = _unseen_version(agent, dst, norm_dst, workspace_rel)
        if refused:
            return refused

    # Open source first; if it doesn't exist or is a symlink/hardlink we
    # want to fail before we've created the destination.
    try:
        src_fd = _safe_open(src, scratch_base, os.O_RDONLY)
    except FileNotFoundError:
        return f"ERROR: scratch source file does not exist: {scratch_rel}"
    except OSError as e:
        m = _path_safety_error(scratch_rel, e)
        if m is not None:
            return m
        raise

    try:
        if mode == "overwrite":
            # Replaced whole, streamed (see _write_text_safe).
            try:
                total = _replace_with(
                    dst,
                    ws_base,
                    lambda out: _stream_copy(src_fd, out),
                    _existing_mode(dst, ws_base),
                )
            except OSError as e:
                m = _path_safety_error(f"workspace/{workspace_rel}", e)
                if m is not None:
                    return m
                raise
            return _copied(total, scratch_rel, workspace_rel)
        dst_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        try:
            dst_fd = _safe_open(dst, ws_base, dst_flags)
        except FileExistsError:
            return (
                f"ERROR: workspace/{workspace_rel} already exists. "
                "Use mode='overwrite' to replace, or pick a different "
                "destination path."
            )
        except OSError as e:
            m = _path_safety_error(f"workspace/{workspace_rel}", e)
            if m is not None:
                return m
            raise
        try:
            total = _stream_copy(src_fd, dst_fd)
        finally:
            os.close(dst_fd)
    finally:
        os.close(src_fd)

    return _copied(total, scratch_rel, workspace_rel)


def _copied(total: int, scratch_rel: str, workspace_rel: str) -> str:
    return (
        f"copied {total} bytes from scratch/{scratch_rel} to workspace/{workspace_rel}"
    )


@_workspace_paths("workspace_path")
async def _copy_from_workspace(agent: Any, args: dict[str, Any]) -> str:
    result, stamp = await asyncio.to_thread(_copy_from_workspace_io, agent, args)
    if stamp is not None:
        # Recorded as _read_workspace does (here, on the agent's loop): the
        # copy can go back over the version it was made from.
        _record_seen(agent, args["workspace_path"], stamp)
        paths = getattr(agent, "read_workspace_paths", None)
        if paths is not None:
            paths.add(_normalize_workspace_path(args["workspace_path"]))
    return result


def _copy_from_workspace_io(
    agent: Any, args: dict[str, Any]
) -> tuple[str, tuple[int, int] | None]:
    workspace_rel = args["workspace_path"]
    scratch_rel = args["scratch_path"]

    ws_base = _workspace_or_error(agent)
    if isinstance(ws_base, str):
        return ws_base, None
    src = _safe_path(str(ws_base), workspace_rel, "workspace")
    scratch_base = Path(agent.scratch_dir)
    dst = _safe_path(str(scratch_base), scratch_rel)
    _make_parents(dst, scratch_base)

    try:
        src_fd = _safe_open(src, ws_base, os.O_RDONLY)
    except FileNotFoundError:
        return f"ERROR: workspace source file does not exist: {workspace_rel}", None
    except OSError as e:
        m = _path_safety_error(f"workspace/{workspace_rel}", e)
        if m is not None:
            return m, None
        raise

    try:
        # (As opened: changed since, it isn't the version that was copied.)
        st = os.fstat(src_fd)
        # Scratch is private to this agent -- always overwrite the dest
        # without the "file exists" handshake. No clobber risk because
        # nobody else writes to this agent's scratch.
        dst_flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
        try:
            dst_fd = _safe_open(dst, scratch_base, dst_flags)
        except OSError as e:
            m = _path_safety_error(scratch_rel, e)
            if m is not None:
                return m, None
            raise
        try:
            total = _stream_copy(src_fd, dst_fd)
        finally:
            os.close(dst_fd)
    finally:
        os.close(src_fd)

    return (
        f"copied {total} bytes from workspace/{workspace_rel} to scratch/{scratch_rel}",
        (st.st_mtime_ns, st.st_size),
    )


def _scrubbed_env(agent: Any | None = None) -> dict[str, str]:
    extras = os.environ.get("TASKGENIE_EXEC_ENV_PASSTHROUGH", "")
    passthrough = _DEFAULT_PASSTHROUGH | {
        k.strip() for k in extras.split(",") if k.strip()
    }
    env = {k: v for k, v in os.environ.items() if k in passthrough}
    # Expose the workspace + scratch paths so exec_code snippets can act on
    # files the worker wrote with `write_workspace`. Without this the agent
    # has no way to run their own deliverable (cwd is scratch, the workspace
    # path is never named anywhere they can see).
    # Python snippets print in UTF-8, whatever the locale.
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    # No __pycache__ folders among the deliverables (a real run shipped one).
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if agent is not None:
        if getattr(agent, "workspace_dir", None):
            env["TASKGENIE_WORKSPACE"] = str(agent.workspace_dir)
        if getattr(agent, "scratch_dir", None):
            env["TASKGENIE_SCRATCH"] = str(agent.scratch_dir)
            home = session_home(agent)
            env.update(_session_home_env(home))
            # What a snippet installs (pip --user, npm -g) runs by name.
            env["PATH"] = os.pathsep.join(
                [*(str(d) for d in _session_bin_dirs(home)), env.get("PATH", "")]
            )
        if getattr(agent, "name", None):
            env.update(_git_identity(agent.name))
    return env


def _git_identity(name: str) -> dict[str, str]:
    """Commits a snippet makes are signed with the agent's name: git won't
    commit without one, and a session's home has no ~/.gitconfig."""
    name = re.sub(r"[\x00-\x1f<>]", "", name).strip() or "TaskGenie agent"
    slug = re.sub(r"[^a-z0-9._-]+", "-", name.lower()).strip("-.") or "agent"
    email = f"{slug}@taskgenie.local"
    return {
        "GIT_AUTHOR_NAME": name,
        "GIT_AUTHOR_EMAIL": email,
        "GIT_COMMITTER_NAME": name,
        "GIT_COMMITTER_EMAIL": email,
    }


def session_home(agent: Any) -> Path:
    """The home of the agent's session that its snippets get: beside the
    session's scratch folders, in the work folder."""
    return Path(agent.scratch_dir).parent.parent / "home"


def _session_bin_dirs(home: Path) -> list[Path]:
    """Where pip (--user) and npm (-g) put the programs they install, under
    a session's home (see `_session_home_env`)."""
    scripts = sysconfig.get_path(
        "scripts",
        sysconfig.get_preferred_scheme("user"),
        vars={"userbase": str(home / ".local")},
    )
    return [Path(scripts), home / ".npm-global" / "bin"]


def _session_home_env(home: Path, cache: Path | None = None) -> dict[str, str]:
    """A home of the session's own for its snippets: config, caches, temp,
    Python's user base, npm's global folder. A `pip install` (falling back
    to --user: the system site-packages isn't writable), an `npm -g` or a
    tool's config lands there. The runner makes the folders (and links the
    image's global Node packages in: taskgenie/execd.py)."""
    env = {
        "HOME": home,
        "TEMP": home / "tmp",
        "TMP": home / "tmp",
        "TMPDIR": home / "tmp",
        "XDG_CONFIG_HOME": home / ".config",
        "XDG_CACHE_HOME": home / ".cache",
        "XDG_DATA_HOME": home / ".local" / "share",
        "PYTHONUSERBASE": home / ".local",
        "npm_config_prefix": home / ".npm-global",
        # Downloads are kept for every session: a package fetched once
        # installs from here next time (the caches are made for concurrent
        # use).
        "PIP_CACHE_DIR": (cache or CONFIG.cache_dir) / "pip",
        "npm_config_cache": (cache or CONFIG.cache_dir) / "npm",
        "UV_CACHE_DIR": (cache or CONFIG.cache_dir) / "uv",
    }
    return {k: str(v) for k, v in env.items()}


def _kill_proc_tree(proc: asyncio.subprocess.Process) -> None:
    """Kill the runner's client for a run (the leader of its own process
    group): its connection closes, and the runner kills everything the run
    started."""
    try:
        os.killpg(proc.pid, 9)
    except OSError:
        try:
            proc.kill()
        except ProcessLookupError:
            pass


def _parses_as_python(code: str) -> ast.Module | None:
    try:
        return ast.parse(code)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None  # (too deep or "too complex" to parse: not ours to run as Python)


def _command_word(code: str) -> str | None:
    """The first word of the code if it names a program (`ls`, `npm`,
    `python3`): shell, even where it also parses as Python (`ls -la` is
    `ls - la`)."""
    words = code.strip().split(None, 1)
    if not words or keyword.iskeyword(words[0]):
        return None
    return words[0] if shutil.which(words[0]) else None


# How Python code starts (and shell never does).
_PYTHON_START = re.compile(
    r"\s*(?:#[^\n]*\n\s*)*(?:import [\w.]+|from [\w.]+ import |def \w+\(|class \w+[(:]|async def |@\w)"
)


def _guess_language(code: str) -> str:
    """`language` left out (two of a live run's argument errors): Python if
    the code is Python, else shell."""
    first = code.lstrip().split("\n", 1)[0]
    if first.startswith("#!"):
        return "python" if "python" in first else "shell"
    tree = _parses_as_python(code)
    if tree is None:
        # Python with a mistake in it, not shell: bash said "import: command
        # not found" (22 times in a live run), Python says where the mistake is.
        return "python" if _PYTHON_START.match(code) else "shell"
    lead = tree.body[0] if tree.body else None
    # A bare expression of names (`pwd`, `ls -la`): a command, if one exists.
    if (
        isinstance(lead, ast.Expr)
        and isinstance(lead.value, (ast.Name, ast.BinOp, ast.UnaryOp))
        and _command_word(code)
    ):
        return "shell"
    return "python"


def _language_hint(language: str, code: str, result: str) -> str:
    """A note when the snippet failed as one language and looks like the
    other (a live run sent Python as shell, and read bash's syntax error)."""
    if "exit_code=0" in result[:200]:
        return ""
    if language == "shell" and "syntax error" in result and _parses_as_python(code):
        return "\n[taskgenie: that's Python code -- run it with language='python']"
    if language == "python" and "SyntaxError" in result and _command_word(code):
        return "\n[taskgenie: that's a shell command -- run it with language='shell']"
    return ""


def _resolve_argv(language: str, code: str) -> list[str] | None:
    if language == "python":
        return [sys.executable, "-c", code]
    if language == "shell":
        return ["/bin/bash", "-c", code]
    return None


# Longer snippets run from a file (Linux caps one argument at 128 KB).
_ARGV_CODE_LIMIT = 64 * 1024


_RUN_FILE = (
    "import runpy, sys; path = sys.argv[1]; sys.argv = sys.argv[1:]; "
    "runpy.run_path(path, run_name='__main__')"
)


def _resolve_file_argv(language: str, path: str) -> list[str] | None:
    """`_resolve_argv` for a snippet saved to `path`."""
    if language == "python":
        # Like `python -c`: the working folder first on sys.path (run as a
        # script, the scratch folder was -- `import game` failed once a
        # snippet was over 64 KB).
        return [sys.executable, "-c", _RUN_FILE, path]
    if language == "shell":
        return ["/bin/bash", path]
    return None


async def _run_subprocess(
    agent: Any, args: dict[str, Any], cwd: str, label: str
) -> str:
    code = args["code"]
    language = args.get("language") or _guess_language(code)
    argv = _resolve_argv(language, code)
    if argv is None:
        return f"[{label} error] no interpreter found for language={language!r}"
    # (In bytes: Linux's limit is on one argument's bytes, and 50,000
    # characters of Chinese are 150,000.)
    if len(code.encode("utf-8")) > _ARGV_CODE_LIMIT:
        # In the agent's scratch (never the workspace: not a deliverable).
        ext = ".py" if language == "python" else ".sh"
        base = Path(agent.scratch_dir)
        snippet = _safe_path(str(base), f".tg-snippet-{uuid.uuid4().hex[:12]}{ext}")
        await asyncio.to_thread(_write_text_safe, snippet, base, code, "create")
        try:
            result = await _run_argv(
                agent,
                _resolve_file_argv(language, str(snippet)) or argv,
                cwd,
                label,
                code,
            )
        finally:
            await asyncio.to_thread(_remove_safe, snippet, base)
    else:
        result = await _run_argv(agent, argv, cwd, label, code)
    return result + _language_hint(language, code, result)


def _remove_safe(p: Path, base: Path) -> None:
    """Delete `p` in `base`, never through a link (see `_open_dir`)."""
    anchor, parts = _route(p, base)
    try:
        dir_fd = _open_dir(anchor, parts[:-1])
    except OSError:
        return
    try:
        os.unlink(parts[-1], dir_fd=dir_fd)
    except OSError:
        pass
    finally:
        os.close(dir_fd)


def runner_argv(
    cwd: str, argv: list[str], home: Path | None = None, *, socket: str | None = None
) -> list[str]:
    """The command that runs `argv` in the runner (taskgenie/execd.py) from
    here, in `cwd` there: started like any program, it passes its stdin,
    stdout, stderr and environment on, and exits as the process did.
    `python -I` on the file itself (standard library only): it must never
    import from the sessions' homes, which agents' `pip install --user`
    writes to (a .pth file there would run in TaskGenie's container)."""
    from taskgenie import execd

    return [
        sys.executable,
        "-I",  # (-I: not even this file's own folder on its path)
        execd.__file__,
        "run",
        "--socket",
        socket or CONFIG.exec_socket,
        "--cwd",
        cwd,
        *(["--home", str(home)] if home is not None else []),
        "--",
        *argv,
    ]


NO_RUNNER = (
    "agents' code runs only in TaskGenie's runner container, and this "
    "TaskGenie has none (TASKGENIE_EXEC_SOCKET isn't set): start TaskGenie "
    "with start.cmd / ./start.sh, or docker compose up"
)


async def _run_argv(
    agent: Any, argv: list[str], cwd: str, label: str, code: str = ""
) -> str:
    """Run `argv` (agents' code, or a command an agent chose) in the
    runner, in `cwd` there, with the scrubbed environment: output capped, a
    timeout, at most TASKGENIE_EXEC_CONCURRENCY at once across every session
    (each on its own thread: a threading semaphore, polled). `code`: what the
    agent wrote, for the workspace's history."""
    if not CONFIG.exec_socket:
        return f"[{label} error] {NO_RUNNER}"
    env = _scrubbed_env(agent)
    home = session_home(agent) if getattr(agent, "scratch_dir", None) else None
    while not _EXEC_SLOTS.acquire(blocking=False):
        await asyncio.sleep(0.05)
    # What the workspace's history gives this agent: what changes while its
    # code runs (versions.py) -- not while it waits for a slot.
    versions = getattr(getattr(agent, "org", None), "versions", None)
    run = versions.code_started(agent, code) if versions else None
    try:
        return await _run_confined(runner_argv(cwd, argv, home), env, label)
    finally:
        _EXEC_SLOTS.release()
        if run is not None:
            run.ended()


async def _run_confined(argv: list[str], env: dict[str, str], label: str) -> str:
    """Run the runner's client `argv` here: its output (the run's, in the
    runner) read as it comes and capped, a timeout. Killing the client --
    the timeout, too much output, the calling agent stopped -- stops the
    run and everything it started, in the runner."""
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd="/",
            env=env,
            # No stdin: a deliverable that calls input() gets end-of-file
            # at once, not a wait to the timeout.
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
    except OSError as e:
        return f"[{label} error] {type(e).__name__}: {e}"
    assert proc.stdout is not None and proc.stderr is not None
    # Read as it comes, keeping only the head and tail of each stream: a
    # snippet printing in a loop must not fill this process's memory (every
    # agent and session shares it). Past _EXEC_OUTPUT_KILL_BYTES it's ended.
    too_much = asyncio.Event()
    outs = (_CappedOutput(too_much), _CappedOutput(too_much))
    readers = [
        asyncio.ensure_future(outs[0].drain(proc.stdout)),
        asyncio.ensure_future(outs[1].drain(proc.stderr)),
    ]
    flood = asyncio.ensure_future(too_much.wait())
    finished = asyncio.ensure_future(asyncio.gather(proc.wait(), *readers))
    # A cancelled gather holds its CancelledError as an exception: read it,
    # or asyncio logs "exception was never retrieved".
    finished.add_done_callback(lambda f: f.cancelled() or f.exception())
    note = ""
    try:
        try:
            waiters: set[asyncio.Future[Any]] = {finished, flood}
            done, _ = await asyncio.wait(
                waiters,
                timeout=CONFIG.exec_timeout_seconds,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if finished not in done:
                _kill_proc_tree(proc)
                if flood in done:
                    note = (
                        f"[{label} stopped: more than "
                        f"{_EXEC_OUTPUT_KILL_BYTES // (1024 * 1024)} MB of output] "
                    )
                else:
                    note = (
                        f"[{label} TIMEOUT: killed after "
                        f"{_duration(CONFIG.exec_timeout_seconds)}] everything it "
                        "started was stopped (the limit: TASKGENIE_EXEC_TIMEOUT). Its "
                        "output up to then is below. For work that takes this long, "
                        "run it with start_job (no per-call limit) and poll "
                        "job_status for its output as it goes; or split the work, "
                        "or save progress to a file and continue from it.\n"
                    )
                # Bounded: the runner ends the rest; the call doesn't wait
                # on it for good.
                try:
                    await asyncio.wait_for(asyncio.shield(finished), _KILL_WAIT_SECONDS)
                except TimeoutError:
                    logger.warning("exec pid %s still running after the kill", proc.pid)
        except asyncio.CancelledError:
            # The calling agent was stopped (Ctrl+C, fired). Kill the snippet
            # too, or a long-running deliverable (a server, a game loop) keeps
            # running after the agent that started it is gone.
            _kill_proc_tree(proc)
            raise
    finally:
        flood.cancel()
        if not finished.done():
            finished.cancel()
            for r in readers:
                r.cancel()
        # Close the pipes now rather than at garbage collection.
        transport = getattr(proc, "_transport", None)
        if transport is not None:
            transport.close()

    if note.startswith(f"[{label} TIMEOUT"):
        return note.rstrip() + _partial_output(outs)
    return (
        f"{note}exit_code={proc.returncode}\n"
        f"--- stdout ---\n{outs[0].text() or '(empty)'}\n"
        f"--- stderr ---\n{outs[1].text() or '(empty)'}"
    )


def _partial_output(outs: tuple[_CappedOutput, _CappedOutput]) -> str:
    """What a timed-out snippet printed before it was killed."""
    out, err = outs[0].text(), outs[1].text()
    if not out and not err:
        return "\n(It printed nothing before it was killed.)"
    return (
        f"\nOutput before the timeout:\n--- stdout ---\n{out or '(empty)'}\n"
        f"--- stderr ---\n{err or '(empty)'}"
    )


class _CappedOutput:
    """One output stream of a snippet, read as it arrives: the first and
    last _EXEC_KEEP_BYTES are kept, the middle only counted."""

    def __init__(self, too_much: asyncio.Event) -> None:
        self.head = bytearray()
        self.tail = bytearray()
        self.total = 0
        self._too_much = too_much

    async def drain(self, stream: asyncio.StreamReader) -> None:
        while chunk := await stream.read(1 << 16):
            self.total += len(chunk)
            room = _EXEC_KEEP_BYTES - len(self.head)
            if room > 0:
                self.head += chunk[:room]
                chunk = chunk[room:]
            if chunk:
                self.tail += chunk
                if len(self.tail) > _EXEC_KEEP_BYTES:
                    del self.tail[: len(self.tail) - _EXEC_KEEP_BYTES]
            if self.total > _EXEC_OUTPUT_KILL_BYTES:
                self._too_much.set()

    def text(self) -> str:
        head = self.head.decode("utf-8", errors="replace")
        if not self.tail:
            return head
        skipped = self.total - len(self.head) - len(self.tail)
        tail = self.tail.decode("utf-8", errors="replace")
        if skipped <= 0:
            return head + tail
        return f"{head}\n[... {skipped:,} bytes of output not kept ...]\n{tail}"


async def _exec_code(agent: Any, args: dict[str, Any]) -> str:
    """Run the snippet with CWD = scratch."""
    logger.debug(f"exec_code: language={args.get('language')}, cwd={agent.scratch_dir}")
    return await _run_subprocess(agent, args, cwd=agent.scratch_dir, label="exec_code")


async def _exec_workspace(agent: Any, args: dict[str, Any]) -> str:
    """Run the snippet with CWD = workspace. Mirrors `exec_code` but
    relative paths resolve against the shared workspace root, so a
    worker who wrote `game.py` via `write_workspace` can immediately
    `python game.py` to verify it runs."""
    base = _workspace_or_error(agent)
    if isinstance(base, str):
        return base
    return await _run_subprocess(agent, args, cwd=str(base), label="exec_workspace")


def scratch_for(agent_id: str, root: str | None = None) -> str:
    """The agent's private scratch dir, always directly inside `root`. New
    ids are already safe (see Agent.__init__); an id from an older session
    that isn't becomes a safe name plus a hash of the id."""
    base = root or str(CONFIG.scratch_dir)
    name = agent_id
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", agent_id):
        safe = re.sub(r"[^A-Za-z0-9_-]+", "_", agent_id).strip("_")[:40] or "agent"
        name = f"{safe}-{hashlib.sha256(agent_id.encode('utf-8')).hexdigest()[:8]}"
    path = os.path.join(base, name)
    _make_dirs(path)
    return path


def register_builtin_work_tools() -> None:
    # Order matters for the agent's reading: present scratch tools first
    # (read/write/exec triplet on scratch), then the workspace tools
    # (list/read/write/edit/exec quintet). Cross-references in tool
    # descriptions resolve in reading order this way.
    # Every role reads its own scratch: that's where a tool result too
    # large to inline is saved (a manager's await_results, a CEO's
    # check_status), and the pointer left in its place says to read_file it.
    REGISTRY.register(
        _READ_FILE_SCHEMA, kind="both", version="1.1", dispatcher=_read_file
    )
    REGISTRY.register(
        _WRITE_FILE_SCHEMA, kind="work", version="1.0", dispatcher=_write_file
    )
    REGISTRY.register(
        _EDIT_FILE_SCHEMA, kind="work", version="1.0", dispatcher=_edit_file
    )
    REGISTRY.register(
        _EXEC_CODE_SCHEMA, kind="work", version="0.3", dispatcher=_exec_code
    )
    # Workspace is shared across all agents in a session: workers write/edit/exec,
    # managers and CEO read to verify deliverables.
    REGISTRY.register(
        _LIST_WORKSPACE_SCHEMA, kind="both", version="1.1", dispatcher=_list_workspace
    )
    # Leads verify for themselves too (read-only): the user's call.
    REGISTRY.register(
        _SEARCH_WORKSPACE_SCHEMA,
        kind="both",
        version="1.1",
        dispatcher=_search_workspace,
    )
    REGISTRY.register(
        _FILE_INFO_SCHEMA, kind="both", version="1.1", dispatcher=_file_info
    )
    REGISTRY.register(
        _WORKSPACE_HISTORY_SCHEMA,
        kind="both",
        version="1.1",
        dispatcher=_workspace_history,
    )
    REGISTRY.register(
        _WORKSPACE_DIFF_SCHEMA, kind="both", version="1.1", dispatcher=_workspace_diff
    )
    REGISTRY.register(
        _RESTORE_WORKSPACE_SCHEMA,
        kind="work",
        version="1.1",
        dispatcher=_restore_workspace,
    )
    REGISTRY.register(
        _READ_WORKSPACE_SCHEMA, kind="both", version="1.1", dispatcher=_read_workspace
    )
    if CONFIG.vision:
        # Workers check what's on screen; leads look at what they review.
        REGISTRY.register(
            _VIEW_IMAGE_SCHEMA, kind="both", version="1.0", dispatcher=_view_image
        )
    REGISTRY.register(
        _WRITE_WORKSPACE_SCHEMA, kind="work", version="1.1", dispatcher=_write_workspace
    )
    REGISTRY.register(
        _EDIT_WORKSPACE_SCHEMA, kind="work", version="1.0", dispatcher=_edit_workspace
    )
    REGISTRY.register(
        _EXEC_WORKSPACE_SCHEMA, kind="work", version="1.0", dispatcher=_exec_workspace
    )
    # Copy tools sit beside the workspace write/edit pair: same mode='create' /
    # 'overwrite' semantics + same hardlink/symlink/TOCTOU defense via
    # _safe_open at both source and destination.
    REGISTRY.register(
        _COPY_TO_WORKSPACE_SCHEMA,
        kind="work",
        version="1.1",
        dispatcher=_copy_to_workspace,
    )
    REGISTRY.register(
        _COPY_FROM_WORKSPACE_SCHEMA,
        kind="work",
        version="1.1",
        dispatcher=_copy_from_workspace,
    )


register_builtin_work_tools()

# Background jobs (start_job ...): register themselves; they build on this
# module, so they're imported last.
from taskgenie.tools import jobs as _jobs  # noqa: F401

# The scan and contents search_workspace / list_workspace share (it builds on
# this module too).
from taskgenie.tools import wsindex
