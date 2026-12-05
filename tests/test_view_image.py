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
from typing import Any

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
    # A JPEG's size comes after its metadata: read from the first 64 KB;
    # buried past them, it counts as the most.
    jpeg = _jpeg(64, 64)
    buried = jpeg[:2] + b"\xff\xe2" + struct.pack(">H", 65535) + b"\x00" * 65533
    buried += b"\xff\xe2" + struct.pack(">H", 20000) + b"\x00" * 19998 + jpeg[2:]
    assert url_tokens(images.data_url("image/jpeg", jpeg)) == images.MIN_IMAGE_TOKENS
    assert url_tokens(images.data_url("image/jpeg", buried)) == images.MAX_IMAGE_TOKENS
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


def _png_header(width: int, height: int) -> bytes:
    """Just a PNG's signature and IHDR: enough to say its size (a picture
    that big needn't be built to test that it's refused)."""
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 0, 0, 0, 0)
    crc = zlib.crc32(b"IHDR" + ihdr) & 0xFFFFFFFF
    return (
        b"\x89PNG\r\n\x1a\n"
        + struct.pack(">I", 13)
        + b"IHDR"
        + ihdr
        + struct.pack(">I", crc)
    )


def test_a_huge_picture_is_refused() -> None:
    """A few hundred KB of PNG can hold a 30000x30000 picture the server
    (and the browser) would decode in full: refused, with how to fix it."""
    a = _agent_with_folders()
    for name, (w, h), ok in (
        ("bomb.png", (30000, 30000), False),
        ("long.png", (20000, 100), False),  # past the side limit
        ("big.png", (6000, 6000), True),  # 36 megapixels: fine
    ):
        Path(a.workspace_dir, name).write_bytes(_png_header(w, h))
        reply = work._view_image_io(a, {"path": name})
        if ok:
            assert isinstance(reply, ImageReply), reply
        else:
            assert isinstance(reply, str) and "can't be shown" in reply, reply
            assert "Scale it down" in reply
    print("[a_huge_picture_is_refused] OK")


def test_a_pipe_is_refused_not_waited_on() -> None:
    """An agent's `mkfifo`: opening it would block until someone writes --
    a worker thread stuck for good. Refused at once (it's not a file)."""
    import os
    from concurrent.futures import ThreadPoolExecutor

    if not hasattr(os, "mkfifo"):
        print("[a_pipe_is_refused_not_waited_on] skipped (no named pipes here)")
        return
    a = _agent_with_folders()
    os.mkfifo(Path(a.workspace_dir, "pipe.png"))
    with ThreadPoolExecutor(1) as pool:
        reply = pool.submit(work._view_image_io, a, {"path": "pipe.png"}).result(
            timeout=10
        )
    assert isinstance(reply, str) and "not a regular file" in reply, reply
    print("[a_pipe_is_refused_not_waited_on] OK")


def _refusal(status: int, message: str) -> Exception:
    import httpx
    from openai import BadRequestError, InternalServerError

    request = httpx.Request("POST", "http://x/v1/chat/completions")
    response = httpx.Response(status, request=request)
    error = BadRequestError if status == 400 else InternalServerError
    return error(message, response=response, body=None)


async def test_a_server_that_refuses_pictures() -> None:
    """A picture stays in an agent's history: if the server refused it,
    every later request of the agent would be. A refused request with
    pictures goes again without them; then one check with a tiny known-good
    picture tells a model that takes no pictures (none are sent to it again)
    from one picture the server couldn't read (only that one is left out).
    A server error that just mentions images stays retryable."""
    from types import SimpleNamespace

    from taskgenie import llm as llm_module
    from taskgenie.images import PICTURE_NOT_READ, PICTURE_NOT_SHOWN
    from taskgenie.llm import LMStudioClient

    def urls_in(messages: list[dict]) -> list[str]:
        return [
            p["image_url"]["url"]
            for m in messages
            if isinstance(m.get("content"), list)
            for p in m["content"]
            if p.get("type") == "image_url"
        ]

    def ok_reply() -> Any:
        msg = SimpleNamespace(content="Looked.", tool_calls=None)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg, finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        )

    def client_with(create: Any) -> LMStudioClient:
        client = LMStudioClient()
        client._make_client = lambda: SimpleNamespace(  # type: ignore[method-assign]
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        client._model = "m"
        return client

    def history(*urls: str) -> list[dict]:
        out: list[dict] = [{"role": "user", "content": "check the title screen"}]
        for i, url in enumerate(urls):
            out += [
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": f"v{i}",
                            "type": "function",
                            "function": {"name": "view_image", "arguments": "{}"},
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": f"v{i}",
                    "content": ImageReply(f"shot{i}.png: PNG", url).content(),
                },
            ]
        return out

    good = images.data_url("image/png", _png(8, 8))
    bad = images.data_url("image/png", _png(9, 9))

    # 1. A model that takes no pictures (400, or llama.cpp's 500): the check
    # is refused too, and no picture goes to it again.
    for status, message in (
        (400, "This model does not support image input"),
        (
            500,
            "image input is not supported - hint: you may need to provide the mmproj",
        ),
    ):
        sent: list[list[dict]] = []

        async def text_only(
            sent: list[list[dict]] = sent,
            status: int = status,
            message: str = message,
            **kwargs: Any,
        ) -> Any:
            sent.append(kwargs["messages"])
            if urls_in(kwargs["messages"]):
                raise _refusal(status, message)
            return ok_reply()

        client = client_with(text_only)
        events = BUS.subscribe()
        try:
            h = history(good)
            result = await client.chat(list(h), agent_id="qa", label="QA")
            assert result["content"] == "Looked." and not client.takes_pictures("m")
            # The request, again without; the check; then nothing more.
            assert (
                len(sent) == 3 and not urls_in(sent[1]) and len(urls_in(sent[2])) == 1
            )
            assert h[-1]["content"][1]["type"] == "image_url", (
                "the history is left as it is"
            )
            await client.chat(list(h), agent_id="qa", label="QA")
            assert len(sent) == 4 and PICTURE_NOT_SHOWN in sent[3][-1]["content"]
            told = []
            while not events.empty():
                e = events.get_nowait()
                if e.kind == "error" and e.agent_id == "qa":
                    told.append(e)
            assert len(told) == 1 and "doesn't take pictures" in told[0].data["message"]
        finally:
            BUS.unsubscribe(events)

    # 2. A model that takes pictures but can't read this one (a truncated
    # screenshot): only that one is left out; the others still go.
    sent = []

    async def one_unreadable(**kwargs: Any) -> Any:
        sent.append(kwargs["messages"])
        if bad in urls_in(kwargs["messages"]):
            raise _refusal(400, "Failed to load image")
        return ok_reply()

    client = client_with(one_unreadable)
    await client.chat(history(good), agent_id="qa")  # carried fine
    await client.chat(
        history(good, bad), agent_id="qa"
    )  # refused, again without, check
    assert client.takes_pictures("m")
    await client.chat(history(good, bad), agent_id="qa")
    last = sent[-1]
    assert urls_in(last) == [good], "the readable picture still goes"
    assert PICTURE_NOT_READ in str(last[-1]["content"])

    # 3. A server error that only mentions images is a server error: retried.
    attempts: list[int] = []

    async def hiccup(**kwargs: Any) -> Any:
        attempts.append(1)
        if len(attempts) == 1:
            raise _refusal(500, "vision encoder ran out of memory")
        return ok_reply()

    saved_retry = CONFIG.llm_retry_seconds
    object.__setattr__(CONFIG, "llm_retry_seconds", 30)
    try:
        client = client_with(hiccup)
        result = await client.chat(history(good), agent_id="qa")
        assert result["content"] == "Looked." and len(attempts) == 2
        assert client.takes_pictures("m") and not client._bad_pictures
    finally:
        object.__setattr__(CONFIG, "llm_retry_seconds", saved_retry)

    # 4. A refusal that isn't about pictures stays what it was.
    async def refuse_all(**kwargs: Any) -> Any:
        raise _refusal(400, "Invalid tool schema")

    client = client_with(refuse_all)
    try:
        await client.chat(history(good))
    except Exception as e:  # noqa: BLE001
        assert "Invalid tool schema" in str(e)
    else:
        raise AssertionError("the refusal was swallowed")
    assert client.takes_pictures("m")

    # And view_image tells an agent whose model takes no pictures.
    a = _agent_with_folders()
    Path(a.workspace_dir, "shot.png").write_bytes(_png(8, 8))
    model = llm_module.LLM._model
    llm_module.LLM.no_pictures.add(model)  # type: ignore[arg-type]
    try:
        reply = work._view_image_io(a, {"path": "shot.png"})
        assert isinstance(reply, str) and "doesn't take pictures" in reply
    finally:
        llm_module.LLM.no_pictures.discard(model)  # type: ignore[arg-type]
    print("[a_server_that_refuses_pictures] OK")


async def test_retries_count_from_the_first_failure() -> None:
    """At scale a call can wait for a slot longer than the retry window:
    the window starts at its first failure, not when the call was made (it
    gave up at once on the first dropped connection)."""
    from types import SimpleNamespace

    import httpx
    from openai import APIConnectionError

    from taskgenie.llm import LMStudioClient

    calls: list[str] = []

    async def create(**kwargs: Any) -> Any:
        who = kwargs["messages"][0]["content"]
        calls.append(who)
        if who == "slow":
            await asyncio.sleep(5)  # holds the only slot past the window
        elif calls.count("queued") == 1:
            raise APIConnectionError(request=httpx.Request("POST", "http://x/v1"))
        msg = SimpleNamespace(content="ok", tool_calls=None)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=msg, finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=1, completion_tokens=1),
        )

    saved = (CONFIG.llm_retry_seconds, CONFIG.max_concurrent_llm, CONFIG.priority_slots)
    # A window longer than the first backoff (~2 s), shorter than the wait.
    object.__setattr__(CONFIG, "llm_retry_seconds", 4)
    object.__setattr__(CONFIG, "max_concurrent_llm", 1)
    # (No reserved slots: an environment's TASKGENIE_PRIORITY_SLOTS -- docker
    # compose puts .env in it -- doesn't fit one slot.)
    object.__setattr__(CONFIG, "priority_slots", 0)
    try:
        client = LMStudioClient()
        client._make_client = lambda: SimpleNamespace(  # type: ignore[method-assign]
            chat=SimpleNamespace(completions=SimpleNamespace(create=create))
        )
        client._model = "m"
        slow = asyncio.ensure_future(client.chat([{"role": "user", "content": "slow"}]))
        await asyncio.sleep(0.1)
        result = await client.chat([{"role": "user", "content": "queued"}])
        assert result["content"] == "ok" and calls.count("queued") == 2
        await slow
    finally:
        object.__setattr__(CONFIG, "llm_retry_seconds", saved[0])
        object.__setattr__(CONFIG, "max_concurrent_llm", saved[1])
        object.__setattr__(CONFIG, "priority_slots", saved[2])
    print("[retries_count_from_the_first_failure] OK")


def test_file_safety() -> None:
    """Edits write through the checked handle; folders are made without
    following a link; reads have a cap; Windows refuses ':'; a write to a
    pipe nobody reads says so."""
    import os

    a = _agent_with_folders()
    ws = Path(a.workspace_dir)
    a.read_workspace_paths = set()
    a.files_touched = {}

    # An edit: in place (same file), mode kept.
    (ws / "run.sh").write_text("echo old\n", encoding="utf-8")
    if hasattr(os, "chmod") and os.name != "nt":
        os.chmod(ws / "run.sh", 0o755)
    before = os.stat(ws / "run.sh")
    msg = work._edit_once(
        ws,
        {"path": "run.sh", "old_text": "old", "new_text": "new"},
        area="workspace",
        shown="workspace/run.sh",
        missing="",
        stale="",
    )
    assert msg.startswith("edited"), msg
    assert (ws / "run.sh").read_text(encoding="utf-8") == "echo new\n"
    after = os.stat(ws / "run.sh")
    if os.name != "nt":
        assert after.st_ino == before.st_ino and after.st_mode == before.st_mode

    # A folder that's a link out of the workspace: nothing made through it.
    outside = Path(tempfile.mkdtemp())
    try:
        (ws / "linked").symlink_to(outside, target_is_directory=True)
        linked = True
    except OSError:
        linked = False  # (Windows without the right to make links)
    if linked:
        try:
            r = work._write_workspace_io(
                a, {"path": "linked/sub/x.txt", "content": "hi"}
            )
        except ValueError as e:  # _safe_path's own check
            r = str(e)
        assert not (outside / "sub").exists() and not (outside / "x.txt").exists(), r

    # Reads have a cap.
    (ws / "big.csv").write_bytes(b"x" * (work.READ_MAX_BYTES + 1))
    r = work._read_workspace_io(a, {"path": "big.csv"})[0]
    assert "too large to read whole" in r and "head, tail or grep" in r, r

    if os.name == "nt":
        try:
            work._safe_path(str(ws), "Chapter 1: The Beginning.md", "workspace")
        except ValueError as e:
            assert "':' can't be in a file name" in str(e)
        else:
            raise AssertionError("':' was taken")
    if hasattr(os, "mkfifo"):
        os.mkfifo(ws / "pipe.txt")
        r = work._write_workspace_io(
            a, {"path": "pipe.txt", "content": "x", "mode": "overwrite"}
        )
        assert "not a regular file" in r, r
    print("[file_safety] OK")


def test_npx_finds_the_global_commands() -> None:
    """npx looks in node_modules/.bin folders and the global prefix's bin,
    never PATH: a session's own npm folder gets links to the global Node
    commands (or `npx tsc` fetches a stranger's "tsc"). What a session
    installed itself isn't replaced."""
    import os

    if os.name == "nt":
        print(
            "[npx_finds_the_global_commands] skipped (Windows: npm's global folder is per session)"
        )
        return
    root = Path(tempfile.mkdtemp())
    (root / "lib" / "node_modules" / "typescript" / "bin").mkdir(parents=True)
    (root / "lib" / "node_modules" / "typescript" / "bin" / "tsc").write_text(
        "#!/bin/sh\n"
    )
    (root / "bin").mkdir()
    (root / "bin" / "tsc").symlink_to("../lib/node_modules/typescript/bin/tsc")
    (root / "bin" / "python3").write_text("not node's")
    saved = work._global_node_bins
    work._global_node_bins = lambda: (root / "bin" / "tsc",)  # type: ignore[assignment]
    try:
        home = Path(tempfile.mkdtemp())
        (home / ".npm-global" / "bin").mkdir(parents=True)
        (home / ".npm-global" / "bin" / "own").write_text("installed by the session")
        env = work._session_home_env(home)
        bins = Path(env["npm_config_prefix"]) / "bin"
        assert (bins / "tsc").is_symlink() and (bins / "tsc").resolve().name == "tsc"
        assert (bins / "own").read_text() == "installed by the session"
        assert not (bins / "python3").exists()
    finally:
        work._global_node_bins = saved  # type: ignore[assignment]
    print("[npx_finds_the_global_commands] OK")


def test_a_jpeg_is_sized_and_named() -> None:
    """A JPEG keeps its size after its metadata: read, it costs what it
    costs (it counted as the most, 4096 tokens)."""
    url = images.data_url("image/jpeg", _jpeg(1280, 720))
    assert url_tokens(url) == 920
    print("[a_jpeg_is_sized_and_named] OK")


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
    await test_a_server_that_refuses_pictures()
    await test_retries_count_from_the_first_failure()


def main() -> None:
    test_what_a_picture_is()
    test_what_a_picture_costs()
    test_view_image_reads_safely()
    test_a_huge_picture_is_refused()
    test_a_pipe_is_refused_not_waited_on()
    test_a_jpeg_is_sized_and_named()
    test_file_safety()
    test_npx_finds_the_global_commands()
    asyncio.run(_amain())
    test_vision_is_on_by_default()
    test_the_snippet_environment()
    test_workers_are_told_their_machine()
    print("All view_image tests passed.")


if __name__ == "__main__":
    main()
