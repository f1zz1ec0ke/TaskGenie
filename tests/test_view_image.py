"""Agents looking at pictures (`view_image`) and the machine their snippets
run on: what a picture is and costs, the reply the model sees (and what
never leaves it: the bus, a compaction's transcript), the snippet
environment (browser, installs, caches, git), and what workers are told.
"""

from __future__ import annotations

import asyncio
import base64
import struct
import sys
import tempfile
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from taskgenie import agent as agent_module
from taskgenie import images, prompts
from taskgenie.agent import Agent
from taskgenie.archivist import _format_messages_for_summary
from taskgenie.config import CONFIG
from taskgenie.context import count_tokens
from taskgenie.events import BUS
from taskgenie.images import ImageReply, image_info, image_tokens, url_tokens
from taskgenie.org import current_org
from taskgenie.tools import work
from taskgenie.tools.registry import REGISTRY
from tests.test_loop import ScriptedLLM, tc


def _png(width: int, height: int) -> bytes:
    """A real (tiny, grey) PNG of this size."""

    def chunk(kind: bytes, body: bytes) -> bytes:
        crc = zlib.crc32(kind + body) & 0xFFFFFFFF
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", crc)

    rows = b"".join(b"\x00" + b"\x80" * width for _ in range(height))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def _jpeg(width: int, height: int) -> bytes:
    """A JPEG's head: SOI, metadata (an EXIF-sized APP1, as a camera or
    browser writes), then the frame with its size."""
    app1 = b"\xff\xe1" + struct.pack(">H", 2 + 200) + b"Exif\x00\x00" + b"\x00" * 194
    sof = b"\xff\xc0" + struct.pack(">HBHHB", 11, 8, height, width, 1) + b"\x01\x11\x00"
    return b"\xff\xd8" + app1 + sof + b"\xff\xd9"


def test_what_a_picture_is() -> None:
    assert image_info(_png(1280, 720)) == images.ImageInfo("image/png", 1280, 720)
    assert image_info(_jpeg(640, 480)) == images.ImageInfo("image/jpeg", 640, 480)
    assert image_info(b"GIF89a" + struct.pack("<HH", 32, 16) + b"\x00" * 8).width == 32
    vp8x = (
        b"RIFF\x00\x00\x00\x00WEBPVP8X"
        + b"\x00" * 8
        + (799).to_bytes(3, "little")
        + (599).to_bytes(3, "little")
    )
    assert image_info(vp8x) == images.ImageInfo("image/webp", 800, 600)
    vp8l_bits = (300 - 1) | ((200 - 1) << 14)
    vp8l = (
        b"RIFF\x00\x00\x00\x00WEBPVP8L"
        + b"\x00" * 4
        + b"\x2f"
        + vp8l_bits.to_bytes(4, "little")
    )
    assert image_info(vp8l) == images.ImageInfo("image/webp", 300, 200)
    vp8 = (
        b"RIFF\x00\x00\x00\x00WEBPVP8 "
        + b"\x00" * 4
        + b"\x00\x00\x00\x9d\x01\x2a"
        + struct.pack("<HH", 64, 48)
    )
    assert image_info(vp8) == images.ImageInfo("image/webp", 64, 48)
    assert image_info(b"<svg xmlns='http://www.w3.org/2000/svg'/>") is None
    assert image_info(b"%PDF-1.7") is None
    print("[what_a_picture_is] OK")


def test_what_a_picture_costs() -> None:
    assert image_tokens(1280, 720) == 40 * 23  # ~920: 32x32 pixels a token
    assert image_tokens(10, 10) == images.MIN_IMAGE_TOKENS
    assert image_tokens(20000, 20000) == images.MAX_IMAGE_TOKENS
    assert image_tokens(None, None) == images.MAX_IMAGE_TOKENS
    url = images.data_url("image/png", _png(1280, 720))
    assert url_tokens(url) == 920, "read from the header alone"
    assert (
        url_tokens(images.data_url("image/jpeg", _jpeg(64, 64)))
        == images.MAX_IMAGE_TOKENS
    )
    # In a conversation's estimate: the picture, not its base64.
    reply = ImageReply("shot.png: PNG", url)
    message = {"role": "tool", "tool_call_id": "c1", "content": reply.content()}
    tokens = count_tokens([message])
    assert 920 <= tokens < 920 + 40, tokens
    assert tokens < len(url) // 3
    print("[what_a_picture_costs] OK")


def _agent_with_folders() -> work.Any:
    root = Path(tempfile.mkdtemp())

    class _Agent:
        name = "QA"
        workspace_dir = str(root / "ws")
        scratch_dir = str(root / "sess" / "agents" / "a1")

    Path(_Agent.workspace_dir).mkdir(parents=True)
    Path(_Agent.scratch_dir).mkdir(parents=True)
    return _Agent()


def test_view_image_reads_safely() -> None:
    a = _agent_with_folders()
    Path(a.workspace_dir, "shots").mkdir()
    Path(a.workspace_dir, "shots", "title.png").write_bytes(_png(1280, 720))
    Path(a.scratch_dir, "s.png").write_bytes(_png(64, 64))
    Path(a.workspace_dir, "logo.svg").write_text("<svg/>", encoding="utf-8")

    reply = work._view_image_io(a, {"path": "shots/title.png"})
    assert isinstance(reply, ImageReply)
    assert reply.text.startswith("workspace/shots/title.png: PNG, 1280x720, ")
    assert reply.url.startswith("data:image/png;base64,")
    assert base64.b64decode(reply.url.split(",", 1)[1]) == _png(1280, 720)
    scratch = work._view_image_io(a, {"path": "s.png", "area": "scratch"})
    assert isinstance(scratch, ImageReply) and "64x64" in scratch.text

    missing = work._view_image_io(a, {"path": "nope.png"})
    assert isinstance(missing, str) and missing.startswith(
        "ERROR: no such file in workspace"
    )
    svg = work._view_image_io(a, {"path": "logo.svg"})
    assert isinstance(svg, str) and "not a picture" in svg and "screenshot" in svg
    bad_area = work._view_image_io(a, {"path": "x.png", "area": "home"})
    assert isinstance(bad_area, str) and bad_area.startswith("ERROR: area")

    saved = images.MAX_IMAGE_BYTES
    work.MAX_IMAGE_BYTES = 100  # type: ignore[attr-defined]
    try:
        big = work._view_image_io(a, {"path": "shots/title.png"})
        assert isinstance(big, str) and "too large" in big and "clip=" in big
    finally:
        work.MAX_IMAGE_BYTES = saved  # type: ignore[attr-defined]

    # Outside the workspace: refused before anything is read.
    for escape in ("../sess/agents/a1/s.png", "/etc/passwd"):
        try:
            work._view_image_io(a, {"path": escape})
        except ValueError:
            pass
        else:
            raise AssertionError(f"{escape} was read")
    print("[view_image_reads_safely] OK")


class _LookingLLM(ScriptedLLM):
    def __init__(self) -> None:
        super().__init__()
        self.seen: list[list[dict]] = []

    def _respond(self, who, turn, messages):
        self.seen.append(list(messages))  # as sent (the history grows after)
        if turn == 0:
            return {
                "content": "Looking at the screenshot, and listing the folder.",
                "tool_calls": [
                    tc("v-1", "view_image", path="title.png"),
                    tc("v-2", "list_workspace"),
                ],
            }
        return {
            "content": "Saw it.",
            "tool_calls": [tc("v-3", "complete", report="The title screen renders.")],
        }


async def test_the_agent_sees_the_picture() -> None:
    assert REGISTRY.dispatcher("view_image") is work._view_image, "on by default"
    saved_llm = agent_module.LLM
    llm = _LookingLLM()
    agent_module.LLM = llm  # type: ignore[assignment]
    events = BUS.subscribe()
    org = current_org()
    saved_roots = (org.workspace_root, org.scratch_root)
    org.workspace_root = tempfile.mkdtemp()
    org.scratch_root = tempfile.mkdtemp()
    try:
        Path(org.workspace_root, "title.png").write_bytes(_png(320, 200))
        worker = Agent(
            name="Viewer", role_type="worker", system_prompt="You are Viewer, a worker."
        )
        result = await worker.run("Check the title screen.")
        assert result.kind == "done", result
        second = llm.seen[1]
        replies = [m for m in second if m.get("role") == "tool"]
        assert [m["tool_call_id"] for m in replies] == ["v-1", "v-2"], (
            "each call answered, in order"
        )
        picture = replies[0]["content"]
        assert isinstance(picture, list) and picture[0]["type"] == "text"
        assert "320x200" in picture[0]["text"]
        assert picture[1]["image_url"]["url"].startswith("data:image/png;base64,")
        assert isinstance(replies[1]["content"], str)
        # The bus (and so events.jsonl, the UI, the narrator) gets the text.
        logged = []
        while not events.empty():
            e = events.get_nowait()
            if e.kind == "tool_result" and e.data.get("tool") == "view_image":
                logged.append(e)
        assert len(logged) == 1 and "base64" not in str(logged[0].data)
        # A compaction's transcript says there was a picture, not its data.
        transcript = _format_messages_for_summary(worker.messages)
        assert "[image]" in transcript and "base64" not in transcript
    finally:
        org.workspace_root, org.scratch_root = saved_roots
        org.agents.clear()
        BUS.unsubscribe(events)
        agent_module.LLM = saved_llm
    print("[the_agent_sees_the_picture] OK")


def test_vision_is_on_by_default() -> None:
    assert CONFIG.vision, "tests run with the default"
    for tools in (REGISTRY.work_tools(), REGISTRY.management_tools()):
        assert "view_image" in {t["function"]["name"] for t in tools}
    assert "SEEING: `view_image`" in prompts.worker_prompt("W", "M", "Build it.")
    assert "`view_image` the screenshots" in prompts.manager_prompt(
        "M", "CEO", "Lead it."
    )
    # A text-only model (TASKGENIE_VISION=false): nobody is told to look.
    object.__setattr__(CONFIG, "vision", False)
    try:
        assert "view_image" not in prompts.worker_prompt("W", "M", "Build it.")
        assert "view_image" not in prompts.manager_prompt("M", "CEO", "Lead it.")
    finally:
        object.__setattr__(CONFIG, "vision", True)
    print("[vision_is_on_by_default] OK")


def test_the_snippet_environment() -> None:
    import os

    a = _agent_with_folders()
    a.name = "Front-end Dev <x>"
    saved = os.environ.get("PLAYWRIGHT_BROWSERS_PATH")
    os.environ["PLAYWRIGHT_BROWSERS_PATH"] = "/opt/playwright"
    try:
        env = work._scrubbed_env(a)
    finally:
        if saved is None:
            os.environ.pop("PLAYWRIGHT_BROWSERS_PATH")
        else:
            os.environ["PLAYWRIGHT_BROWSERS_PATH"] = saved
    # The installed browser is found (last run: 4 failures, then a 700 MB
    # download into the session).
    assert env["PLAYWRIGHT_BROWSERS_PATH"] == "/opt/playwright"
    # Commits are signed with the agent's name (no `<`, `>` or controls).
    assert env["GIT_AUTHOR_NAME"] == env["GIT_COMMITTER_NAME"] == "Front-end Dev x"
    assert env["GIT_AUTHOR_EMAIL"] == "front-end-dev-x@taskgenie.local"
    # What pip --user / npm -g install runs by name: their folders lead PATH.
    home = Path(a.scratch_dir).parent.parent / "home"
    first = [Path(p) for p in env["PATH"].split(os.pathsep)[:2]]
    assert first == work._session_bin_dirs(home), first
    assert all(str(d).startswith(str(home)) for d in first)
    # Downloads are shared between sessions, under TaskGenie's data folder.
    cache = Path(CONFIG.data_dir).resolve() / "cache"
    assert env["PIP_CACHE_DIR"] == str(cache / "pip")
    assert env["npm_config_cache"] == str(cache / "npm")
    assert env["UV_CACHE_DIR"] == str(cache / "uv")
    print("[the_snippet_environment] OK")


def test_workers_are_told_their_machine() -> None:
    note = prompts.machine_note()
    assert f"Python {sys.version_info.major}.{sys.version_info.minor}" in note
    assert "TOOL REQUEST" in note and note in prompts.worker_prompt("W", "M", "Do it.")
    assert note not in prompts.manager_prompt("M", "CEO", "Lead it.")
    if sys.platform == "win32":
        assert "convert" not in note.split("programs:", 1)[1], (
            "Windows' convert converts disks"
        )
    saved = CONFIG.exec_sandbox
    object.__setattr__(CONFIG, "exec_sandbox", "docker")
    prompts.machine_note.cache_clear()
    try:
        assert prompts.machine_note() == "", "snippets run in another image"
    finally:
        object.__setattr__(CONFIG, "exec_sandbox", saved)
        prompts.machine_note.cache_clear()
    print("[workers_are_told_their_machine] OK")


async def _amain() -> None:
    await test_the_agent_sees_the_picture()


def main() -> None:
    test_what_a_picture_is()
    test_what_a_picture_costs()
    test_view_image_reads_safely()
    asyncio.run(_amain())
    test_vision_is_on_by_default()
    test_the_snippet_environment()
    test_workers_are_told_their_machine()
    print("All view_image tests passed.")


if __name__ == "__main__":
    main()
