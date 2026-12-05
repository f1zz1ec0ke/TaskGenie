"""Built-in worker tool schemas + dispatchers.

Dispatchers are registered with the global ToolRegistry and look up the
calling agent's scratch directory to scope file operations.
"""

from __future__ import annotations

import asyncio
import errno
import functools
import hashlib
import logging
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import sysconfig
import threading
import time
import uuid
import zipfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import IO, Any

from taskgenie.config import CONFIG
from taskgenie.images import (
    MAX_IMAGE_BYTES,
    ImageReply,
    data_url,
    image_info,
    too_big,
)
from taskgenie.tools.registry import REGISTRY

logger = logging.getLogger(__name__)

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
# Windows programs need these to work at all (without SYSTEMROOT, Python's
# asyncio, sockets and pip fail with WinError 10106). None are secrets.
_WINDOWS_PASSTHROUGH = {
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "USERPROFILE",
    "APPDATA",
    "LOCALAPPDATA",
    "PROGRAMDATA",
    "PROGRAMFILES",
    "PROGRAMFILES(X86)",
    "PROGRAMW6432",
    "COMMONPROGRAMFILES",
    "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
}

# After killing a timed-out snippet, wait at most this long for it.
_KILL_WAIT_SECONDS = 5.0
_CREATE_SUSPENDED = 0x00000004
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
            "file. Distinct from `read_file` (your private scratch)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Path relative to the workspace root.",
                }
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
            "  - 'overwrite': replaces existing content WHOLESALE. Use ONLY when you are "
            "regenerating a file from scratch with NO regard for prior content (e.g. you "
            "did NOT call read_workspace on this path). If you read the file first, you "
            "should be editing, not overwriting.\n"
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
            "List every file currently in the shared workspace, with byte sizes. Use this "
            "to discover what teammates have produced, to verify a subordinate actually "
            "delivered files (not just claimed to in their report), or to plan how a new "
            "file should fit alongside the existing ones."
        ),
        "parameters": {"type": "object", "properties": {}},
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
            "  - 'overwrite': replaces the workspace file. If you previously "
            "read_workspace'd the destination, the response carries the same "
            "lost-update warning write_workspace emits -- read-then-overwrite is the "
            "anti-pattern. Use `edit_workspace` for surgical changes."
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
            "private, no clobber-warning needed). Records the source path the same way "
            "`read_workspace` does, so a later `copy_to_workspace(..., mode='overwrite')` "
            "back to the same workspace path still surfaces the lost-update warning."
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
            "background job) is stopped when it returns: start and test it within one "
            "snippet. The operator may run snippets in a sandbox with no network: if a "
            "download fails, say so in your report instead of retrying."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "language": {"type": "string", "enum": ["python", "shell"]},
                "code": {"type": "string"},
            },
            "required": ["language", "code"],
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
            "The mirror of `exec_code` (which runs in scratch). Same timeout, same "
            "env-scrub semantics. State does NOT persist between calls. Env vars "
            "`$TASKGENIE_WORKSPACE` (the CWD's absolute path) and `$TASKGENIE_SCRATCH` "
            "(your private dir) are BOTH exposed, so a snippet that reads from one and "
            "writes to the other can.\n\n"
            "Use `exec_code` instead when your snippet doesn't touch workspace at all "
            "-- quick math, regex check, scratch-only file transform."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "language": {"type": "string", "enum": ["python", "shell"]},
                "code": {"type": "string"},
            },
            "required": ["language", "code"],
        },
    },
}


_PATH_FORBIDDEN_RE = re.compile(r"[\x00-\x1f\x7f]")
# Windows device names: a "file" called NUL (or nul.txt, CON, COM1...) is
# the device, and writing to it reports success while the data is gone.
_WINDOWS_DEVICES = frozenset(
    {"con", "prn", "aux", "nul", "conin$", "conout$"}
    | {f"com{i}" for i in range(10)}
    | {f"lpt{i}" for i in range(10)}
    | {"com¹", "com²", "com³", "lpt¹", "lpt²", "lpt³"}
)


def _windows_device_part(rel_path: str) -> str | None:
    for part in re.split(r"[\\/]", rel_path):
        stem = part.split(".", 1)[0].rstrip(" ").lower()
        if stem in _WINDOWS_DEVICES:
            return part
    return None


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


def _plain_path(p: Path) -> Path:
    """`p` without Windows' extended-length prefix (\\\\?\\). `resolve()`
    keeps that prefix when a folder on the path appears while it runs -- one
    another agent's write just created (CPython's ntpath.realpath strips it
    only if a second lookup fails the same way as the first) -- and the
    containment check would then refuse a path inside the workspace: 1 in 2
    concurrent writes into new folders, in a stress test."""
    s = str(p)
    if s.startswith("\\\\?\\UNC\\"):
        return Path("\\\\" + s[len("\\\\?\\UNC\\") :])
    if s.startswith("\\\\?\\"):
        return Path(s[len("\\\\?\\") :])
    return p


def _safe_path(scratch_dir: str, rel_path: str, area: str = "scratch") -> Path:
    bad = _PATH_FORBIDDEN_RE.search(rel_path)
    if bad is not None:
        raise ValueError(
            f"path contains control character {bad.group()!r} (0x"
            f"{ord(bad.group()):02x}): {rel_path!r}"
        )
    if os.name == "nt" and (device := _windows_device_part(rel_path)) is not None:
        raise ValueError(
            f"{device!r} is a Windows device name, not a file (NUL, CON, COM1... "
            f"even with an extension): pick another name: {rel_path!r}"
        )
    if os.name == "nt" and ":" in rel_path:
        # "notes: draft.md" would write a hidden stream named " draft.md" of
        # an empty "notes" (NTFS): the content reads back, but no listing,
        # export or person sees it.
        raise ValueError(
            f"':' can't be in a file name on Windows (it would hide the content in "
            f"a stream of the file before it): use '-' instead: {rel_path!r}"
        )
    base = _plain_path(Path(scratch_dir).resolve())
    base.mkdir(parents=True, exist_ok=True)
    target = _plain_path((base / rel_path).resolve())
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


def _make_parents(p: Path, base: Path | str) -> None:
    """Make `p`'s missing parent folders inside `base` without following a
    link: a folder swapped for one while they're made can't send the new
    folders (or the file after them) elsewhere. POSIX: each folder is made
    and opened (O_NOFOLLOW) relative to the one before. Elsewhere: made,
    then checked to be inside (the file's own open checks again)."""
    root = _plain_path(Path(base).resolve())
    parts = p.parent.relative_to(root).parts
    if not parts:
        return
    if hasattr(os, "O_DIRECTORY") and os.mkdir in os.supports_dir_fd:
        flags = os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_NOFOLLOW", 0)  # pylint: disable=no-member -- POSIX-only (hasattr above)
        fd = os.open(root, flags)
        try:
            for part in parts:
                try:
                    os.mkdir(part, dir_fd=fd)
                except FileExistsError:
                    pass
                try:
                    nxt = os.open(part, flags, dir_fd=fd)
                except OSError as e:
                    if e.errno in (errno.ELOOP, errno.ENOTDIR):
                        raise _UnsafeOpenError(
                            e.errno,
                            f"refused: {part!r} in the path is a link or a file, not a folder",
                        ) from None
                    raise
                os.close(fd)
                fd = nxt
        finally:
            os.close(fd)
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    real = _plain_path(Path(os.path.realpath(p.parent)))
    if real != root and root not in real.parents:
        raise _UnsafeOpenError(
            errno.EXDEV, f"refused: {p.parent!r} leads outside its folder"
        )


# The most read_file / read_workspace return: a bigger file is read in part
# from a snippet (head, tail, grep). Whole, it held hundreds of MB in the
# process every session shares, and came back in thousands of pieces.
READ_MAX_BYTES = 4 * 1024 * 1024


class _TooLargeError(OSError):
    """A file over READ_MAX_BYTES (see `_read_text_safe`)."""


class _UnsafeOpenError(OSError):
    """Raised by `_safe_open` when the post-open verification detects a
    hardlink, a parent-component symlink traversal, or any other path
    escape. Distinct from ELOOP (leaf symlink, caught by O_NOFOLLOW) so
    dispatchers can produce a precise error message for the agent.
    """


def _fd_real_path(fd: int) -> str | None:
    """The canonical path of an open file descriptor, or None where the
    platform can't tell us."""
    if sys.platform == "win32":
        import ctypes
        import msvcrt
        from ctypes import wintypes

        get_final_path = ctypes.windll.kernel32.GetFinalPathNameByHandleW
        get_final_path.argtypes = [
            wintypes.HANDLE,
            wintypes.LPWSTR,
            wintypes.DWORD,
            wintypes.DWORD,
        ]
        get_final_path.restype = wintypes.DWORD
        size = 32768
        buf = ctypes.create_unicode_buffer(size)
        n = get_final_path(msvcrt.get_osfhandle(fd), buf, size, 0)
        if n == 0 or n >= size:
            return None
        path = buf.value
        # \\?\C:\dir -> C:\dir ; \\?\UNC\server\share -> \\server\share
        if path.startswith("\\\\?\\UNC\\"):
            return "\\\\" + path[8:]
        if path.startswith("\\\\?\\"):
            return path[4:]
        return path
    proc_link = f"/proc/self/fd/{fd}"
    if not os.path.exists(proc_link):
        return None
    try:
        return os.readlink(proc_link)
    except OSError:
        return None


def _safe_open(p: Path, base: Path, base_flags: int, perm: int = 0o600) -> int:
    """Open `p` defensively against the full path-safety attack surface:

      1. Leaf symlink -- `O_NOFOLLOW` on the open call (kernel-level).
      2. Hardlink -- after open, `fstat` the fd and refuse if
         `st_nlink > 1`. `O_NOFOLLOW` does NOT cover this; a hardlink
         shares an inode with another path but has its own dirent that
         isn't a symlink, so the open succeeds.
      3. Parent-component symlink (TOCTOU race where an attacker plants
         `subdir` as a symlink between `_safe_path`'s validation and the
         open) -- after open, read the fd's true path via
         `/proc/self/fd/N` (Linux) and re-verify containment against
         `base.resolve()`. `O_NOFOLLOW` only protects the LEAF, not
         intermediate components, so the kernel happily traverses
         `subdir -> /tmp` and opens `/tmp/file.txt`.

    On Windows (no `O_NOFOLLOW`) a symlink leaf is refused after the open,
    and the parent check uses the handle's final path
    (`GetFinalPathNameByHandle`) instead of /proc. On other systems
    without `/proc/self/fd` (macOS) the parent-component check is skipped;
    we still get hardlink + leaf-symlink protection. (This confines the
    file tools; agents' code is a different matter: README, Safety.)
    """
    flags = base_flags
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    # A named pipe (an agent's `mkfifo`) would block the open until someone
    # writes to it -- a worker thread stuck for good. Non-blocking, the open
    # returns, and the type check below refuses it. (No effect on a file.)
    if hasattr(os, "O_NONBLOCK"):
        flags |= os.O_NONBLOCK
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY

    # Defer O_TRUNC until AFTER the post-open validation. If we let the
    # kernel truncate at open time, a hardlink-to-/etc/passwd would be
    # truncated to zero BEFORE we got a chance to refuse the write -- our
    # "refused" return value would arrive with /etc/passwd already empty.
    # The caller's `os.write` (or `ftruncate(fd, 0)` for overwrite) does
    # the actual content change, after validation has cleared it.
    defer_trunc = bool(flags & os.O_TRUNC)
    if defer_trunc:
        flags &= ~os.O_TRUNC
    # If we're using O_CREAT|O_EXCL (mode='create'), the kernel atomically
    # creates the file at the leaf BEFORE our post-open validation runs.
    # If validation then rejects (e.g. parent symlink escaped), we want to
    # rollback the create so we don't leave zero-byte detritus in the
    # attacker-controlled location. Safe to unlink because EXCL guarantees
    # WE created the file just now.
    created_excl = bool(flags & os.O_EXCL) and bool(flags & os.O_CREAT)

    fd = os.open(str(p), flags, perm)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise _UnsafeOpenError(
                errno.EINVAL,
                f"refused: {p!r} is not a regular file (a pipe, device or folder)",
            )
        if hasattr(st, "st_nlink") and st.st_nlink > 1:
            raise _UnsafeOpenError(
                errno.EMLINK,
                f"refused: {p!r} is a hardlink (st_nlink={st.st_nlink}); "
                "multiple paths reference this inode, distrust for I/O",
            )

        # Windows has no O_NOFOLLOW: refuse a symlink leaf here instead
        # (the containment check below catches one swapped in after this).
        if sys.platform == "win32" and os.path.islink(p):
            raise _UnsafeOpenError(errno.ELOOP, f"refused: {p!r} is a symlink")
        # Parent-component TOCTOU re-check. The fd's CANONICAL path, after
        # all symlink resolution (/proc/self/fd/N on Linux, the handle's
        # final path on Windows). If it lands outside the base, the kernel
        # followed a planted symlink between validation and open.
        actual = _fd_real_path(fd)
        if actual is not None:
            actual_p = Path(actual)
            base_resolved = Path(base).resolve()
            if actual_p != base_resolved and base_resolved not in actual_p.parents:
                raise _UnsafeOpenError(
                    errno.ENOTRECOVERABLE
                    if hasattr(errno, "ENOTRECOVERABLE")
                    else errno.EACCES,
                    f"refused: {p!r} resolves to {actual!r} which "
                    f"escapes base {str(base_resolved)!r} (likely a "
                    "parent-component symlink planted after validation)",
                )
        # All checks passed -- now safe to apply the deferred truncate.
        if defer_trunc:
            os.ftruncate(fd, 0)
    except BaseException:
        if created_excl:
            # Roll back the empty file we just atomically created via
            # O_EXCL so the attacker-controlled location (if any) is
            # left clean. Best-effort; ignore if unlink fails.
            try:
                os.unlink(str(p))
            except OSError:
                pass
        os.close(fd)
        raise

    return fd


def _write_text_safe(p: Path, base: Path, content: str, mode: str) -> None:
    """UTF-8 write defended against symlink + hardlink + parent-TOCTOU.

    `mode` chooses the open semantics:
      - 'create'    -> O_CREAT|O_EXCL  (fails if exists, atomically)
      - 'overwrite' -> O_CREAT|O_TRUNC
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

    fd = _safe_open(p, base, flags)
    try:
        data = content.encode("utf-8")
        view = memoryview(data)
        while view:
            n = os.write(fd, view)
            view = view[n:]
    finally:
        os.close(fd)


def _read_text_safe(p: Path, base: Path, limit: int | None = None) -> str:
    """UTF-8 read with the same safety guarantees as `_write_text_safe`.

    Raises FileNotFoundError when `p` doesn't exist (caller maps to a
    friendly tool error string); raises `_UnsafeOpenError` on hardlink
    or parent-symlink traversal.
    """
    fd = _safe_open(p, base, os.O_RDONLY)
    try:
        if limit is not None and (size := os.fstat(fd).st_size) > limit:
            raise _TooLargeError(errno.EFBIG, f"{size} bytes")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(fd, 1 << 16)
            if not chunk:
                break
            chunks.append(chunk)
    finally:
        os.close(fd)
    return b"".join(chunks).decode("utf-8")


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


def _read_file_io(agent: Any, args: dict[str, Any]) -> str:
    base = _scratch_base(agent)
    p = _safe_path(str(base), args["path"])
    try:
        return _read_text_safe(p, base, READ_MAX_BYTES)
    except FileNotFoundError:
        return f"ERROR: file does not exist: {args['path']}"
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
    base.mkdir(parents=True, exist_ok=True)
    return base


def _normalize_workspace_path(p: str) -> str:
    """Canonicalise a workspace-relative path so `./game.py`, `game.py`,
    and `dir/../game.py` all hash to the same key in `read_workspace_paths`."""
    return os.path.normpath(p)


async def _read_workspace(agent: Any, args: dict[str, Any]) -> str:
    text, read = await asyncio.to_thread(_read_workspace_io, agent, args)
    if read:
        # Record so write_workspace(mode='overwrite') can warn the agent
        # about read-then-overwrite (lost-update anti-pattern) even after a
        # compaction took the original tool_call out of agent.messages.
        # Normalised so `./foo` and `foo` are the same lookup key. Here, on
        # the agent's loop: its saves read this set.
        paths = getattr(agent, "read_workspace_paths", None)
        if paths is not None:
            paths.add(_normalize_workspace_path(args["path"]))
    return text


def _read_workspace_io(agent: Any, args: dict[str, Any]) -> tuple[str, bool]:
    """(what the agent sees, whether the file was read)."""
    base = _workspace_or_error(agent)
    if isinstance(base, str):
        return base, False
    p = _safe_path(str(base), args["path"], "workspace")
    try:
        text = _read_text_safe(p, base, READ_MAX_BYTES)
    except FileNotFoundError:
        return f"ERROR: file does not exist in workspace: {args['path']}", False
    except OSError as e:
        msg = _path_safety_error(f"workspace/{args['path']}", e)
        if msg is not None:
            return msg, False
        raise
    return text, True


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
    area = args.get("area") or "workspace"
    if area == "workspace":
        base = _workspace_or_error(agent)
        if isinstance(base, str):
            return base
    elif area == "scratch":
        base = _scratch_base(agent)
    else:
        return f"ERROR: area must be 'workspace' or 'scratch', not {area!r}"
    path = args["path"]
    p = _safe_path(str(base), path, area)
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


async def _write_workspace(agent: Any, args: dict[str, Any]) -> str:
    return await asyncio.to_thread(
        _under_file_lock, _write_workspace_io, agent, args, args.get("path")
    )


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
        return f"wrote (created) {len(content)} chars to workspace/{args['path']}"

    if mode == "overwrite":
        # Lost-update detector: if this agent previously read this path,
        # appending a warning to the tool response makes the model aware
        # they're about to make the read+overwrite mistake. We still write
        # (overwrite is a legitimate sometimes-tool), but the warning steers
        # next-turn decisions toward edit_workspace.
        previously_read = norm_path in _agent_read_workspace_paths(agent)
        try:
            _write_text_safe(p, base, content, "overwrite")
        except OSError as e:
            msg = _path_safety_error(f"workspace/{args['path']}", e)
            if msg is not None:
                return msg
            raise
        msg = f"wrote (overwrote) {len(content)} chars to workspace/{args['path']}"
        if previously_read:
            msg += (
                "\nWARNING: you previously read this file and then overwrote it. "
                "If you intended to MODIFY it, you just may have lost another "
                "agent's concurrent changes. Use `edit_workspace(old_text, "
                "new_text)` for read-then-modify cycles -- it surfaces conflicts "
                "as errors instead of as silent data loss."
            )
        return msg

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
        return f"appended {len(content)} chars to workspace/{args['path']}"

    return f"ERROR: unknown mode {mode!r}; expected one of create / overwrite / append"


async def _edit_workspace(agent: Any, args: dict[str, Any]) -> str:
    return await asyncio.to_thread(
        _under_file_lock, _edit_workspace_io, agent, args, args.get("path")
    )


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
        stale="Re-read it (`read_file`) and retry with its actual current text.",
    )


def _edit_once(
    base: Path, args: dict[str, Any], *, area: str, shown: str, missing: str, stale: str
) -> str:
    """Replace the one occurrence of old_text in a file under `base` with
    new_text."""
    p = _safe_path(str(base), args["path"], area)
    try:
        current = _read_text_safe(p, base)
    except FileNotFoundError:
        return f"ERROR: {shown} does not exist. {missing}"
    except OSError as e:
        msg = _path_safety_error(shown, e)
        if msg is not None:
            return msg
        raise
    old = args["old_text"]
    new = args["new_text"]
    count = current.count(old)
    if count == 0:
        return f"ERROR: old_text not found in {shown}. {stale}"
    if count > 1:
        return (
            f"ERROR: old_text appears {count} times in {shown}; "
            "the edit is ambiguous. Include more surrounding context in old_text so "
            "it matches exactly once."
        )
    updated = current.replace(old, new, 1)
    # Written back through a handle opened (and checked) like the read's:
    # a temp file and a rename by path would follow a folder swapped for a
    # link in between, and land outside. In place, like write_workspace's
    # overwrite (the caller holds the file's lock); the mode stays.
    fd = _safe_open(p, base, os.O_RDWR)
    try:
        os.ftruncate(fd, 0)
        view = memoryview(updated.encode("utf-8"))
        while view:
            n = os.write(fd, view)
            view = view[n:]
    finally:
        os.close(fd)
    return f"edited {shown} ({len(old)} chars -> {len(new)} chars)"


def is_link(path: Path | str) -> bool:
    """A symlink -- or, on Windows, a junction or other reparse point, which
    `is_symlink` doesn't report and `os.walk(followlinks=False)` follows.
    An entry that can't be inspected counts as one (don't follow it)."""
    try:
        st = os.lstat(path)
    except OSError:
        return True
    if stat.S_ISLNK(st.st_mode):
        return True
    reparse = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return bool(getattr(st, "st_file_attributes", 0) & reparse)


def walk_files(base: Path) -> Iterator[Path]:
    """Every entry under `base` that isn't a directory, sorted, without
    descending into linked directories (a link to a file is yielded --
    callers that open files go through _safe_open, which refuses it)."""
    for root, dirs, files in os.walk(base, followlinks=False):
        here = Path(root)
        dirs[:] = sorted(d for d in dirs if not is_link(here / d))
        for name in sorted(files):
            yield here / name


async def _list_workspace(agent: Any, args: dict[str, Any]) -> str:
    base = _workspace_or_error(agent)
    if isinstance(base, str):
        return base
    # In a thread: a workspace with tens of thousands of files (say after
    # an `npm install` in it) takes seconds to walk.
    return await asyncio.to_thread(_workspace_listing, base)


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
# Most files a listing shows; the rest are counted. Per directory too, so
# one folder of thousands (data, generated files) can't hide the others.
_LIST_MAX_FILES = 2000
_LIST_DIR_FILES = 200


def _workspace_listing(base: Path) -> str:
    entries: list[tuple[str, str]] = []  # (relative_path, annotation)
    symlinks: list[tuple[str, str]] = []
    skipped_dirs: list[str] = []
    more = 0
    for root, dirs, files in os.walk(base, followlinks=False):
        here = Path(root)
        keep = []
        for d in sorted(dirs):
            full = here / d
            if is_link(full):
                symlinks.append(
                    (str(full.relative_to(base)), "(linked directory, not followed)")
                )
            elif d in _UNLISTED_DIRS:
                skipped_dirs.append(str(full.relative_to(base)))
            else:
                keep.append(d)
        dirs[:] = keep
        in_dir = 0
        dir_more = 0
        for name in sorted(files):
            # edit_workspace tempfiles: internal, left only by a kill mid-edit.
            if name.endswith(".tg-edit-tmp"):
                continue
            p = here / name
            rel = p.relative_to(base)
            # lstat avoids following symlinks; surface them explicitly so a
            # planted link is visible rather than blending in as a regular
            # file. Also recon-resistant -- the agent can't use list_workspace
            # to confirm a planted symlink's target is readable.
            try:
                st = p.lstat()
            except OSError:
                continue
            if is_link(p):
                try:
                    target = os.readlink(str(p))
                except OSError:
                    target = "?"
                symlinks.append((str(rel), f"→ {target}"))
                continue
            if stat.S_ISREG(st.st_mode):
                if len(entries) >= _LIST_MAX_FILES:
                    more += 1
                elif in_dir >= _LIST_DIR_FILES:
                    dir_more += 1
                else:
                    in_dir += 1
                    entries.append((str(rel), f"{st.st_size} bytes"))
            # Sockets / pipes / etc. are ignored for the listing.
        if dir_more:
            where = str(here.relative_to(base)) if here != base else "."
            entries.append((f"{where}{os.sep}...", f"and {dir_more:,} more files here"))
    if not entries and not symlinks and not skipped_dirs:
        return "(workspace is empty)"
    lines = [f"workspace root: {base}"]
    for rel_str, annot in entries:
        lines.append(f"  {rel_str}  ({annot})")
    if more:
        lines.append(
            f"  ... and {more:,} more files (list a subdirectory's files with exec, or read what you need)"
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


def zip_workspace(base: Path, limit: int, out: IO[bytes]) -> None:
    """The project dir as a zip, written to `out`, without following links
    out of it. Each file is opened like an agent's read (`_safe_open`): a
    link, hardlink or pipe -- or a file swapped for a link after the walk
    saw it -- is left out, never followed or waited on. Raises
    FileNotFoundError if it doesn't exist, ValueError past `limit` bytes of
    files."""
    if not base.exists():
        raise FileNotFoundError("the project directory doesn't exist yet")
    total = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as zf:
        for full in walk_files(base):
            # Links (symlinks, junctions) aren't followed out of the workspace.
            if is_link(full) or full.name.endswith(".tg-edit-tmp"):
                continue
            try:
                fd = _safe_open(full, base, os.O_RDONLY)
            except OSError:
                continue  # a link, hardlink or pipe -- or gone meanwhile
            try:
                st = os.fstat(fd)
                total += st.st_size
                if total > limit:
                    raise ValueError(f"the project is over {limit // (1024 * 1024)} MB")
                info = zipfile.ZipInfo(
                    (Path(base.name) / full.relative_to(base)).as_posix(),
                    date_time=max(
                        time.localtime(st.st_mtime)[:6], (1980, 1, 1, 0, 0, 0)
                    ),
                )
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = (st.st_mode & 0xFFFF) << 16
                with zf.open(info, "w") as dst:
                    while chunk := os.read(fd, 1 << 20):
                        dst.write(chunk)
            finally:
                os.close(fd)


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


async def _copy_to_workspace(agent: Any, args: dict[str, Any]) -> str:
    return await asyncio.to_thread(
        _under_file_lock,
        _copy_to_workspace_io,
        agent,
        args,
        args.get("workspace_path"),
    )


# Workspace writes to one file happen one at a time: two edits read, change
# and replace a file -- run together, one would overwrite the other's
# change and both report success. Striped (a fixed set of locks by path),
# so the locks don't grow with the number of files.
_FILE_LOCKS = tuple(threading.Lock() for _ in range(64))


def _under_file_lock(
    fn: Callable[[Any, dict[str, Any]], str],
    agent: Any,
    args: dict[str, Any],
    rel: Any,
) -> str:
    base = str(getattr(agent, "workspace_dir", "") or "")
    key = os.path.normcase(os.path.abspath(os.path.join(base, str(rel or ""))))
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

    # Lost-update warning if the worker previously read the destination
    # path from workspace. Mirrors the write_workspace(mode='overwrite')
    # check so cross-tool behaviour is consistent.
    norm_dst = _normalize_workspace_path(workspace_rel)
    previously_read = mode == "overwrite" and norm_dst in _agent_read_workspace_paths(
        agent
    )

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
        if mode == "create":
            dst_flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        else:
            dst_flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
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

    msg = (
        f"copied {total} bytes from scratch/{scratch_rel} to workspace/{workspace_rel}"
    )
    if previously_read:
        msg += (
            "\nWARNING: you previously read this workspace file and then "
            "overwrote it via copy_to_workspace. If you intended to modify "
            "rather than replace, you may have lost another agent's "
            "concurrent changes. Use `edit_workspace(old_text, new_text)` "
            "for read-then-modify cycles."
        )
    return msg


async def _copy_from_workspace(agent: Any, args: dict[str, Any]) -> str:
    result = await asyncio.to_thread(_copy_from_workspace_io, agent, args)
    if result.startswith("copied "):
        # Recorded as _read_workspace does (here, on the agent's loop), so a
        # later copy_to_workspace(mode='overwrite') back to the same path
        # gets the lost-update warning.
        paths = getattr(agent, "read_workspace_paths", None)
        if paths is not None:
            paths.add(_normalize_workspace_path(args["workspace_path"]))
    return result


def _copy_from_workspace_io(agent: Any, args: dict[str, Any]) -> str:
    workspace_rel = args["workspace_path"]
    scratch_rel = args["scratch_path"]

    ws_base = _workspace_or_error(agent)
    if isinstance(ws_base, str):
        return ws_base
    src = _safe_path(str(ws_base), workspace_rel, "workspace")
    scratch_base = Path(agent.scratch_dir)
    dst = _safe_path(str(scratch_base), scratch_rel)
    _make_parents(dst, scratch_base)

    try:
        src_fd = _safe_open(src, ws_base, os.O_RDONLY)
    except FileNotFoundError:
        return f"ERROR: workspace source file does not exist: {workspace_rel}"
    except OSError as e:
        m = _path_safety_error(f"workspace/{workspace_rel}", e)
        if m is not None:
            return m
        raise

    try:
        # Scratch is private to this agent -- always overwrite the dest
        # without the "file exists" handshake. No clobber risk because
        # nobody else writes to this agent's scratch.
        dst_flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
        try:
            dst_fd = _safe_open(dst, scratch_base, dst_flags)
        except OSError as e:
            m = _path_safety_error(scratch_rel, e)
            if m is not None:
                return m
            raise
        try:
            total = _stream_copy(src_fd, dst_fd)
        finally:
            os.close(dst_fd)
    finally:
        os.close(src_fd)

    return (
        f"copied {total} bytes from workspace/{workspace_rel} to scratch/{scratch_rel}"
    )


def _scrubbed_env(agent: Any | None = None) -> dict[str, str]:
    extras = os.environ.get("TASKGENIE_EXEC_ENV_PASSTHROUGH", "")
    passthrough = _DEFAULT_PASSTHROUGH | {
        k.strip() for k in extras.split(",") if k.strip()
    }
    if os.name == "nt":
        # os.environ's keys are upper-case on Windows.
        passthrough = {k.upper() for k in passthrough} | _WINDOWS_PASSTHROUGH
    env = {k: v for k, v in os.environ.items() if k in passthrough}
    # Expose the workspace + scratch paths so exec_code snippets can act on
    # files the worker wrote with `write_workspace`. Without this the agent
    # has no way to run their own deliverable (cwd is scratch, the workspace
    # path is never named anywhere they can see).
    # Python snippets print in UTF-8 (on Windows a pipe otherwise gets the
    # ANSI code page, and printing a check mark or an emoji crashes).
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    # No __pycache__ folders among the deliverables (a real run shipped one).
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    if agent is not None:
        if getattr(agent, "workspace_dir", None):
            env["TASKGENIE_WORKSPACE"] = str(agent.workspace_dir)
        if getattr(agent, "scratch_dir", None):
            env["TASKGENIE_SCRATCH"] = str(agent.scratch_dir)
            home = Path(agent.scratch_dir).parent.parent / "home"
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


@functools.cache
def _global_node_bins() -> tuple[Path, ...]:
    """The commands of the globally installed Node packages (tsc, playwright,
    ...), looked up once: `npm prefix -g`'s bin folder, its links into the
    prefix's lib/node_modules. Empty without npm, or on Windows (its global
    folder is in APPDATA, which a session has its own of)."""
    npm = shutil.which("npm")
    if npm is None or os.name == "nt":
        return ()
    try:
        out = subprocess.run(
            [npm, "prefix", "-g"],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ()
    prefix = Path(out)
    bin_dir, modules = prefix / "bin", (prefix / "lib" / "node_modules").resolve()
    if not bin_dir.is_dir():
        return ()
    found = []
    for entry in sorted(bin_dir.iterdir()):
        try:
            if entry.is_symlink() and modules in entry.resolve().parents:
                found.append(entry)
        except OSError:
            continue
    return tuple(found)


def _link_global_node_bins(bin_dir: Path) -> None:
    """Link the global Node commands into a session's own npm bin folder.
    npx looks for a command in the project's node_modules/.bin folders and
    the global prefix's bin -- never PATH -- and a snippet's global prefix
    is its session's (so `npm -g` works): without these, `npx tsc` fetches
    and runs whatever registry package is called "tsc". What a session
    installs itself (`npm -g`) replaces a link, and isn't touched."""
    bins = _global_node_bins()
    if not bins:
        return
    bin_dir.mkdir(parents=True, exist_ok=True)
    for entry in bins:
        link = bin_dir / entry.name
        if not os.path.lexists(link):
            try:
                link.symlink_to(entry)
            except OSError:
                pass


def _session_bin_dirs(home: Path) -> list[Path]:
    """Where pip (--user) and npm (-g) put the programs they install, under
    a session's home (see `_session_home_env`)."""
    scripts = sysconfig.get_path(
        "scripts",
        sysconfig.get_preferred_scheme("user"),
        vars={"userbase": str(home / ".local")},
    )
    npm = (
        home / "AppData" / "Roaming" / "npm"
        if os.name == "nt"
        else home / ".npm-global" / "bin"
    )
    return [Path(scripts), npm]


def _session_home_env(home: Path) -> dict[str, str]:
    """A home of the session's own for its snippets: profile, app data,
    temp and Python's user base. A `pip install` (falling back to --user:
    the system site-packages isn't writable), an `npm -g` or a tool's
    config lands there -- never in the user site-packages TaskGenie itself
    runs from, or your real profile. Tidiness, not security: a snippet can
    still name any path."""
    dirs = {
        "HOME": home,
        "USERPROFILE": home,
        "APPDATA": home / "AppData" / "Roaming",
        "LOCALAPPDATA": home / "AppData" / "Local",
        "TEMP": home / "tmp",
        "TMP": home / "tmp",
        "TMPDIR": home / "tmp",
        "XDG_CONFIG_HOME": home / ".config",
        "XDG_CACHE_HOME": home / ".cache",
        "XDG_DATA_HOME": home / ".local" / "share",
        "PYTHONUSERBASE": home / ".local",
    }
    for d in dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    env = {k: str(v) for k, v in dirs.items()}
    if os.name != "nt":
        # npm -g into the home (on Windows it already goes to APPDATA's).
        prefix = home / ".npm-global"
        env["npm_config_prefix"] = str(prefix)
        _link_global_node_bins(prefix / "bin")
    # Downloads are kept for every session: a package fetched once installs
    # from here next time (the caches are made for concurrent use).
    shared = Path(CONFIG.data_dir).resolve() / "cache"
    env["PIP_CACHE_DIR"] = str(shared / "pip")
    env["npm_config_cache"] = str(shared / "npm")
    env["UV_CACHE_DIR"] = str(shared / "uv")
    return env


class _WindowsJob:
    """A Windows job object holding a snippet's process and everything it
    starts. The snippet is started suspended and only resumed once it's in
    the job, so nothing it does escapes it. The job:

    - kills every process in it when it's closed -- when the call returns,
      times out or is cancelled (nothing a snippet starts outlives it);
    - caps how many processes it may have and how much memory they use
      together (TASKGENIE_EXEC_MAX_PROCESSES, TASKGENIE_EXEC_MEMORY_MB);
    - keeps it off other programs' windows, the clipboard, system settings
      and logging off / shutting down."""

    handle: Any = None  # the job's HANDLE
    _k32: Any = None

    # JOBOBJECT_BASIC_LIMIT_INFORMATION.LimitFlags
    _LIMIT_ACTIVE_PROCESS = 0x0008
    _LIMIT_JOB_MEMORY = 0x0200
    _LIMIT_DIE_ON_UNHANDLED_EXCEPTION = 0x0400
    _LIMIT_KILL_ON_JOB_CLOSE = 0x2000
    # JOBOBJECT_BASIC_UI_RESTRICTIONS: other processes' window handles,
    # the clipboard, system parameters, display settings, global atoms,
    # desktops, logging off / shutting down.
    _UI_RESTRICTIONS = 0x01 | 0x02 | 0x04 | 0x08 | 0x10 | 0x20 | 0x40 | 0x80

    def __init__(
        self, process_handle: int, *, max_processes: int, memory_mb: int
    ) -> None:
        if sys.platform != "win32":
            raise OSError("job objects are Windows-only")
        # pylint: disable=no-member -- Windows-only ctypes names (pylint doesn't narrow on sys.platform)
        import ctypes
        from ctypes import wintypes

        class _Basic(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class _Extended(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _Basic),
                ("IoInfo", ctypes.c_uint64 * 6),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.CreateJobObjectW.argtypes = [wintypes.LPVOID, wintypes.LPCWSTR]
        k32.SetInformationJobObject.argtypes = [
            wintypes.HANDLE,
            ctypes.c_int,
            wintypes.LPVOID,
            wintypes.DWORD,
        ]
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k32.TerminateJobObject.argtypes = [wintypes.HANDLE, wintypes.UINT]
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        self._k32 = k32
        self.handle = k32.CreateJobObjectW(None, None)
        if not self.handle:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            limits = _Extended()
            limits.BasicLimitInformation.LimitFlags = (
                self._LIMIT_KILL_ON_JOB_CLOSE
                | self._LIMIT_DIE_ON_UNHANDLED_EXCEPTION
                | (self._LIMIT_ACTIVE_PROCESS if max_processes > 0 else 0)
                | (self._LIMIT_JOB_MEMORY if memory_mb > 0 else 0)
            )
            limits.BasicLimitInformation.ActiveProcessLimit = max(0, max_processes)
            limits.JobMemoryLimit = max(0, memory_mb) * 1024 * 1024
            extended_limit_information = 9
            if not k32.SetInformationJobObject(
                self.handle,
                extended_limit_information,
                ctypes.byref(limits),
                ctypes.sizeof(limits),
            ):
                raise ctypes.WinError(ctypes.get_last_error())
            ui = wintypes.DWORD(self._UI_RESTRICTIONS)
            basic_ui_restrictions = 4
            if not k32.SetInformationJobObject(
                self.handle, basic_ui_restrictions, ctypes.byref(ui), ctypes.sizeof(ui)
            ):
                raise ctypes.WinError(ctypes.get_last_error())
            # Children started from here on join the job too.
            if not k32.AssignProcessToJobObject(self.handle, process_handle):
                raise ctypes.WinError(ctypes.get_last_error())
        except OSError:
            self.close()
            raise

    @staticmethod
    def resume(process_handle: int) -> None:
        """Resume a process started suspended (CREATE_SUSPENDED)."""
        if sys.platform != "win32":
            raise OSError("job objects are Windows-only")
        # pylint: disable=no-member -- Windows-only ctypes names
        import ctypes
        from ctypes import wintypes

        ntdll = ctypes.WinDLL("ntdll")
        ntdll.NtResumeProcess.argtypes = [wintypes.HANDLE]
        ntdll.NtResumeProcess.restype = ctypes.c_long
        status = ntdll.NtResumeProcess(process_handle)
        if status != 0:
            raise OSError(f"NtResumeProcess failed (NTSTATUS {status & 0xFFFFFFFF:#x})")

    def kill(self) -> None:
        if self.handle:
            self._k32.TerminateJobObject(self.handle, 1)

    def close(self) -> None:
        """Close the job -- and, with kill-on-close, end what's left in it."""
        if self.handle:
            self._k32.CloseHandle(self.handle)
            self.handle = None


# The environment variable a local snippet's processes carry (see
# _run_confined), and how long its output may stay open after it exits.
_SNIPPET_MARK = "TASKGENIE_SNIPPET"
_OUTPUT_GRACE_SECONDS = 2.0


async def _exit_of(proc: asyncio.subprocess.Process) -> None:
    """Returns once `proc` itself has exited (its returncode is set then;
    proc.wait() returns only once its output pipes are closed too)."""
    while proc.returncode is None:
        await asyncio.sleep(0.2)


def _kill_marked(marker: str) -> int:
    """Kill the processes carrying `marker` in their environment: what a
    snippet started that left its process group (`setsid`, a daemonized
    server) and would outlive the call. Linux (/proc); elsewhere nothing.
    How many were killed."""
    if sys.platform == "win32":
        return 0  # (a job object holds Windows snippets)
    proc_dir = Path("/proc")
    if not proc_dir.is_dir():
        return 0
    needle = f"{_SNIPPET_MARK}={marker}".encode()
    me = os.getpid()
    killed = 0
    for entry in proc_dir.iterdir():
        if not entry.name.isdigit() or int(entry.name) == me:
            continue
        try:
            environ = (entry / "environ").read_bytes()
        except OSError:
            continue  # gone, or not ours to read
        if needle in environ.split(b"\0"):
            try:
                os.kill(int(entry.name), signal.SIGKILL)  # pylint: disable=no-member -- POSIX-only
                killed += 1
            except OSError:
                pass
    return killed


def _kill_proc_tree(
    proc: asyncio.subprocess.Process, on_posix: bool, job: _WindowsJob | None = None
) -> None:
    """Kill a subprocess and any children it spawned.

    On POSIX (after start_new_session=True) the subprocess is the leader
    of its own process group; killpg targets the whole group. On Windows
    or if killpg fails for any reason, fall back to killing the parent
    directly -- best-effort.
    """
    if on_posix and sys.platform != "win32":
        try:
            os.killpg(proc.pid, signal.SIGKILL)  # pylint: disable=no-member -- POSIX-only
            return
        except (ProcessLookupError, PermissionError, OSError):
            # Group already gone, or we never managed to put the child in
            # its own group; fall through to the direct kill below.
            pass
    if job is not None:
        job.kill()
        return
    if sys.platform == "win32":
        # No job object: kill the process tree by parent id.
        try:
            subprocess.run(  # fixed argv: our own child's pid
                ["taskkill", "/T", "/F", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=10,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        proc.kill()
    except ProcessLookupError:
        pass


def _is_wsl_launcher(path: str) -> bool:
    """WSL's bash.exe (in the Windows dir, or the WindowsApps alias) runs
    the snippet inside a Linux VM, without our scrubbed environment."""
    full = os.path.normcase(os.path.abspath(path))
    windows = os.path.normcase(os.environ.get("SystemRoot", r"C:\Windows"))
    return full.startswith(os.path.join(windows, "")) or "windowsapps" in full


def _find_shell() -> str | None:
    if os.name != "nt":
        return shutil.which("bash") or shutil.which("sh")
    # Git for Windows' bash: on PATH, next to git.exe, or where it installs.
    candidates = [shutil.which("bash")]
    git = shutil.which("git")
    if git:
        for up in Path(git).resolve().parents[:3]:
            candidates += [
                str(up / "bin" / "bash.exe"),
                str(up / "usr" / "bin" / "bash.exe"),
            ]
    for var, sub in (
        ("ProgramFiles", "Git"),
        ("ProgramW6432", "Git"),
        ("LOCALAPPDATA", os.path.join("Programs", "Git")),
    ):
        base = os.environ.get(var)
        if base:
            candidates.append(os.path.join(base, sub, "bin", "bash.exe"))
    candidates.append(shutil.which("sh"))
    for found in candidates:
        if found and os.path.isfile(found) and not _is_wsl_launcher(found):
            return found
    return None


def _resolve_argv(language: str, code: str) -> list[str] | None:
    if language == "python":
        return [sys.executable, "-c", code]
    if language == "shell":
        shell = _find_shell()
        if shell:
            return [shell, "-c", code]
        if os.name == "nt":
            return [os.environ.get("COMSPEC", "cmd.exe"), "/c", code]
        return None
    return None


# Longer snippets run from a file: Windows caps a command line at ~32K
# characters (cmd.exe at 8K).
_ARGV_CODE_LIMIT = 7000


def _resolve_file_argv(language: str, path: str) -> list[str] | None:
    """`_resolve_argv` for a snippet saved to `path`."""
    if language == "python":
        return [sys.executable, path]
    if language == "shell":
        shell = _find_shell()
        if shell:
            return [shell, path]
        if os.name == "nt":
            return [os.environ.get("COMSPEC", "cmd.exe"), "/c", path]
    return None


async def _run_subprocess(
    agent: Any, args: dict[str, Any], cwd: str, label: str
) -> str:
    if CONFIG.exec_sandbox == "docker":
        return await _run_sandboxed(agent, args, cwd, label)
    language = args["language"]
    code = args["code"]
    argv = _resolve_argv(language, code)
    if argv is None:
        return f"[{label} error] no interpreter found for language={language!r}"
    snippet: Path | None = None
    if len(code) > _ARGV_CODE_LIMIT:
        # In the agent's scratch (never the workspace: not a deliverable).
        ext = ".py" if language == "python" else (".sh" if _find_shell() else ".cmd")
        snippet = Path(agent.scratch_dir) / f".tg-snippet-{uuid.uuid4().hex[:12]}{ext}"
        snippet.write_text(code, encoding="utf-8", newline="\n")
        argv = _resolve_file_argv(language, str(snippet)) or argv
    try:
        return await _run_argv(agent, argv, cwd, label)
    finally:
        if snippet is not None:
            snippet.unlink(missing_ok=True)


async def _run_sandboxed(agent: Any, args: dict[str, Any], cwd: str, label: str) -> str:
    """Run the snippet in a fresh Docker container (taskgenie/sandbox.py)
    that sees only the workspace, the agent's scratch and a home of the
    session's own. Never on the host instead: if Docker isn't there, the
    snippet doesn't run."""
    from taskgenie.events import SESSION_ID
    from taskgenie.sandbox import HOME, SANDBOX, SCRATCH, WORKSPACE

    error = await SANDBOX.ensure_ready()
    if error:
        return (
            f"[{label} error] the sandbox isn't available, so the snippet didn't run "
            f"(TASKGENIE_EXEC_SANDBOX=docker): {error}"
        )
    language = args["language"]
    if language == "python":
        ext, interpreter = ".py", "python"
    elif language == "shell":
        ext, interpreter = ".sh", "bash"
    else:
        return f"[{label} error] no interpreter found for language={language!r}"
    scratch = Path(agent.scratch_dir)
    scratch.mkdir(parents=True, exist_ok=True)
    home = scratch.parent.parent / "home-sandbox"
    home.mkdir(parents=True, exist_ok=True)
    tag = uuid.uuid4().hex[:12]
    snippet = scratch / f".tg-snippet-{tag}{ext}"
    snippet.write_text(args["code"], encoding="utf-8", newline="\n")
    mounts = [(str(scratch), SCRATCH), (str(home), HOME)]
    workspace = getattr(agent, "workspace_dir", None)
    if workspace and Path(workspace).is_dir():
        mounts.append((str(workspace), WORKSPACE))
    in_scratch = Path(cwd).resolve() == scratch.resolve()
    env = {
        "HOME": HOME,
        "PYTHONUSERBASE": f"{HOME}/.local",
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PIP_DISABLE_PIP_VERSION_CHECK": "1",
        "TMPDIR": "/tmp",
        "TASKGENIE_WORKSPACE": WORKSPACE,
        "TASKGENIE_SCRATCH": SCRATCH,
        "npm_config_prefix": f"{HOME}/.npm-global",
        **_git_identity(agent.name),
    }
    # What the operator chose to pass on (TASKGENIE_EXEC_ENV_PASSTHROUGH).
    for key in os.environ.get("TASKGENIE_EXEC_ENV_PASSTHROUGH", "").split(","):
        key = key.strip()
        if key and key in os.environ:
            env[key] = os.environ[key]
    name = f"taskgenie-snip-{tag}"
    argv, client_env = SANDBOX.snippet_argv(
        name=name,
        workdir=SCRATCH if in_scratch else WORKSPACE,
        mounts=mounts,
        env=env,
        command=[interpreter, f"{SCRATCH}/{snippet.name}"],
        session=SESSION_ID.get(),
    )
    try:
        return await _run_argv(
            agent, argv, str(scratch), label, env=client_env, container=name
        )
    finally:
        snippet.unlink(missing_ok=True)


async def _run_argv(
    agent: Any,
    argv: list[str],
    cwd: str,
    label: str,
    *,
    env: dict[str, str] | None = None,
    container: str | None = None,
) -> str:
    # At most TASKGENIE_EXEC_CONCURRENCY snippets at once, across every
    # session (each on its own thread: a threading semaphore, polled).
    while not _EXEC_SLOTS.acquire(blocking=False):
        await asyncio.sleep(0.05)
    try:
        return await _run_confined(
            agent, argv, cwd, label, env=env, container=container
        )
    finally:
        _EXEC_SLOTS.release()


async def _run_confined(
    agent: Any,
    argv: list[str],
    cwd: str,
    label: str,
    *,
    env: dict[str, str] | None = None,
    container: str | None = None,
) -> str:
    """Run `argv` with its output capped and a timeout. `env`: the process's
    environment (default: the scrubbed one). `container`: the snippet's
    Docker container, removed if the run doesn't end by itself (stopping
    the docker client alone would leave it running)."""
    Path(cwd).mkdir(parents=True, exist_ok=True)
    marker = None
    if env is None:
        await asyncio.to_thread(_global_node_bins)  # once (it runs npm): off the loop
        env = _scrubbed_env(agent)
        # What the snippet starts carries this: found and ended when the
        # call ends, even if it left the process group (setsid, a daemon).
        marker = uuid.uuid4().hex
        env[_SNIPPET_MARK] = marker

    # start_new_session puts the child in its own process group on POSIX so
    # we can kill the whole group on timeout. Without this, a snippet like
    # `bash -c "sleep 9999 &"` would leave the inner sleep orphaned even
    # after we kill the shell. Windows doesn't support it (or process groups
    # in the same way) -- fall back to plain proc.kill() there.
    on_posix = os.name != "nt"
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv,
            cwd=cwd,
            env=env,
            # No stdin. Inheriting it would hand the snippet TaskGenie's own
            # terminal: a deliverable that calls input() would steal
            # keystrokes typed at TaskGenie's own prompts (or hang to the timeout).
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=on_posix,
            # Windows: suspended until it's in its job (below), so not even
            # its first instruction runs unconfined.
            creationflags=_CREATE_SUSPENDED if sys.platform == "win32" else 0,
        )
    except FileNotFoundError as e:
        return f"[{label} error] could not launch {argv[0]}: {e}"
    except OSError as e:
        return f"[{label} error] {type(e).__name__}: {e}"

    job: _WindowsJob | None = None
    if sys.platform == "win32":
        popen = proc._transport.get_extra_info("subprocess")  # type: ignore[attr-defined]
        try:
            job = _WindowsJob(
                int(popen._handle),
                max_processes=CONFIG.exec_max_processes,
                memory_mb=CONFIG.exec_memory_mb,
            )
            _WindowsJob.resume(int(popen._handle))
        except OSError as e:
            # Not confined: it doesn't run at all.
            if job is not None:
                job.close()
            proc.kill()
            await proc.wait()
            return f"[{label} error] couldn't confine the snippet to a job object: {e}"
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
    # Its exit, as soon as it happens: proc.wait() also waits for its output
    # pipes to close, which a process it left in the background holds open.
    exited = asyncio.ensure_future(_exit_of(proc))
    finished = asyncio.ensure_future(asyncio.gather(proc.wait(), *readers))
    # A cancelled gather holds its CancelledError as an exception: read it,
    # or asyncio logs "exception was never retrieved".
    finished.add_done_callback(lambda f: f.cancelled() or f.exception())
    note = ""
    ended = False  # by itself (not killed, cancelled or cut off)
    try:
        try:
            waiters: set[asyncio.Future[Any]] = {finished, flood, exited}
            done, _ = await asyncio.wait(
                waiters,
                timeout=CONFIG.exec_timeout_seconds,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if exited in done and flood not in done and finished not in done:
                # It exited, but something it started in the background (a
                # dev server: `npm run dev & ...`) still holds its output:
                # the call waited for that to the timeout. A moment for the
                # output to finish, then those processes end with it.
                try:
                    await asyncio.wait_for(
                        asyncio.shield(finished), _OUTPUT_GRACE_SECONDS
                    )
                except TimeoutError:
                    _kill_proc_tree(proc, on_posix, job)
                    note = (
                        f"[{label}: it exited, leaving processes running in the "
                        "background; they were stopped (whatever a snippet starts "
                        "ends with it -- a server for a test goes in the same "
                        "snippet as the test)]\n"
                    )
                    try:
                        await asyncio.wait_for(
                            asyncio.shield(finished), _KILL_WAIT_SECONDS
                        )
                    except TimeoutError:
                        logger.warning(
                            "exec pid %s: output still open after the kill", proc.pid
                        )
                done = {finished}
            ended = finished in done
            if finished not in done:
                _kill_proc_tree(proc, on_posix, job)
                if flood in done:
                    note = (
                        f"[{label} stopped: more than "
                        f"{_EXEC_OUTPUT_KILL_BYTES // (1024 * 1024)} MB of output] "
                    )
                else:
                    note = (
                        f"[{label} TIMEOUT after {CONFIG.exec_timeout_seconds}s] "
                        "process killed. Consider shorter / chunked work.\n"
                    )
                # Bounded: something that survived the kill and still holds
                # the pipes must not hang the call (the agent, its manager).
                try:
                    await asyncio.wait_for(asyncio.shield(finished), _KILL_WAIT_SECONDS)
                except TimeoutError:
                    logger.warning("exec pid %s still running after the kill", proc.pid)
        except asyncio.CancelledError:
            # The calling agent was stopped (Ctrl+C, fired). Kill the snippet
            # too, or a long-running deliverable (a server, a game loop) keeps
            # running after the agent that started it is gone.
            _kill_proc_tree(proc, on_posix, job)
            raise
    finally:
        flood.cancel()
        exited.cancel()
        if not finished.done():
            finished.cancel()
            for r in readers:
                r.cancel()
        if container is not None and not ended:
            from taskgenie.sandbox import SANDBOX

            # Shielded: if this task is cancelled meanwhile, the removal
            # still finishes (and the cancellation goes on).
            await asyncio.shield(SANDBOX.remove(container))
        if on_posix and sys.platform != "win32":
            # Whatever it left running in its group ends with it (Windows:
            # the job's kill-on-close does this).
            try:
                os.killpg(proc.pid, signal.SIGKILL)  # pylint: disable=no-member -- POSIX-only
            except (ProcessLookupError, PermissionError, OSError):
                pass
            if marker is not None:
                # And what left the group. (Shielded: a cancellation goes on
                # after it.)
                await asyncio.shield(asyncio.to_thread(_kill_marked, marker))
        # Close the pipes now rather than at garbage collection (Windows
        # warns about, and leaks, transports left open).
        transport = getattr(proc, "_transport", None)
        if transport is not None:
            transport.close()
        if job is not None:
            job.close()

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
        return ""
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
    os.makedirs(path, exist_ok=True)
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
        _LIST_WORKSPACE_SCHEMA, kind="both", version="1.0", dispatcher=_list_workspace
    )
    REGISTRY.register(
        _READ_WORKSPACE_SCHEMA, kind="both", version="1.0", dispatcher=_read_workspace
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
        version="1.0",
        dispatcher=_copy_to_workspace,
    )
    REGISTRY.register(
        _COPY_FROM_WORKSPACE_SCHEMA,
        kind="work",
        version="1.0",
        dispatcher=_copy_from_workspace,
    )


register_builtin_work_tools()
