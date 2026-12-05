"""Pictures an agent looks at (`view_image`): what a file is, and what it
costs the model.

A picture goes to the model as a `data:` URL inside the tool's reply (OpenAI
content parts: a text part, then an `image_url` part), so the agent sees it
as the result of its call. Vision models size a picture in tokens of 32x32
pixels (16-pixel patches merged 2x2: Qwen's vision encoders), between 8 and
4096 of them: a 1280x720 screenshot is about 920 tokens.
"""

from __future__ import annotations

import base64
import struct
import threading
import zlib
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

# Pixels per token side, and the bounds a server scales a picture into.
PIXELS_PER_TOKEN = 32
MIN_IMAGE_TOKENS = 8
MAX_IMAGE_TOKENS = 4096
# Bigger files are refused (the agent is told to take a smaller one): the
# picture is resent with every request until the history is compacted.
MAX_IMAGE_BYTES = 8 * 1024 * 1024
# And bigger pictures: a few hundred KB of PNG can hold a 30000x30000 picture
# that the server (and the browser showing it) would decode in full, ~2.7
# GB, before scaling it down to MAX_IMAGE_TOKENS anyway.
MAX_IMAGE_PIXELS = 40_000_000
MAX_IMAGE_SIDE = 16384
# What's sent in a picture's place (see LMStudioClient.chat): for a model
# that doesn't take pictures, and for one picture a server couldn't read.
PICTURE_NOT_SHOWN = "[picture not shown: the model server doesn't take pictures]"
PICTURE_NOT_READ = "[picture not shown: the model server couldn't read this picture]"
PICTURE_EARLIER = (
    "[earlier picture not shown again: the model server takes only so many per "
    "request, so only the newest are sent]"
)


@dataclass(frozen=True)
class ImageInfo:
    mime: str
    width: int | None
    height: int | None

    @property
    def kind(self) -> str:
        return self.mime.split("/", 1)[1].upper()


@dataclass(frozen=True)
class ImageReply:
    """A tool's reply carrying a picture: `text` is what the log, the UI and
    the agent read; `url` (a data: URL) is the picture."""

    text: str
    url: str

    def content(self) -> list[dict[str, Any]]:
        return [
            {"type": "text", "text": self.text},
            {"type": "image_url", "image_url": {"url": self.url}},
        ]


def _gif_size(data: bytes) -> tuple[int, int]:
    """A GIF's size: its logical screen, or its frames' extent if larger --
    a 1x1 screen can hold a 12000x12000 frame, which a decoder allocates
    (the screen alone let one past the size cap). As far as `data` goes."""
    width, height = struct.unpack("<HH", data[6:10])
    i = 13
    if len(data) > 10 and data[10] & 0x80:  # a global colour table
        i += 3 << ((data[10] & 7) + 1)
    while i < len(data):
        block = data[i]
        if block == 0x2C and i + 10 <= len(data):  # an image (a frame)
            left, top, w, h = struct.unpack("<HHHH", data[i + 1 : i + 9])
            width, height = max(width, left + w), max(height, top + h)
            packed = data[i + 9]
            i += 10
            if packed & 0x80:  # a local colour table
                i += 3 << ((packed & 7) + 1)
            i += 1  # the LZW code size
        elif block == 0x21 and i + 2 <= len(data):  # an extension
            i += 2
        else:
            break  # the trailer, or something else: done
        while i < len(data) and data[i]:  # data sub-blocks, to the empty one
            i += data[i] + 1
        i += 1
    return width, height


def image_info(data: bytes) -> ImageInfo | None:
    """The kind and size of a PNG, JPEG, GIF or WebP file; None for anything
    else (an SVG, a PDF, text)."""
    if data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 24:
        width, height = struct.unpack(">II", data[16:24])
        return ImageInfo("image/png", width, height)
    if data[:6] in (b"GIF87a", b"GIF89a") and len(data) >= 10:
        return ImageInfo("image/gif", *_gif_size(data))
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ImageInfo("image/webp", *_webp_size(data))
    if data[:3] == b"\xff\xd8\xff":
        return ImageInfo("image/jpeg", *_jpeg_size(data))
    return None


def _webp_size(data: bytes) -> tuple[int | None, int | None]:
    chunk = data[12:16]
    if chunk == b"VP8X" and len(data) >= 30:
        return (
            1 + int.from_bytes(data[24:27], "little"),
            1 + int.from_bytes(data[27:30], "little"),
        )
    if chunk == b"VP8 " and len(data) >= 30:
        width, height = struct.unpack("<HH", data[26:30])
        return width & 0x3FFF, height & 0x3FFF
    if chunk == b"VP8L" and len(data) >= 25:
        bits = int.from_bytes(data[21:25], "little")
        return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
    return None, None


# Start-of-frame markers: the ones that carry the picture's size.
_JPEG_FRAMES = {
    0xC0,
    0xC1,
    0xC2,
    0xC3,
    0xC5,
    0xC6,
    0xC7,
    0xC9,
    0xCA,
    0xCB,
    0xCD,
    0xCE,
    0xCF,
}


def _jpeg_size(data: bytes) -> tuple[int | None, int | None]:
    i = 2
    while i + 9 <= len(data):
        if data[i] != 0xFF:
            return None, None
        marker = data[i + 1]
        if marker == 0xFF:  # fill byte
            i += 1
            continue
        if marker == 0x01 or 0xD0 <= marker <= 0xD8:  # no length
            i += 2
            continue
        if marker in _JPEG_FRAMES:
            height, width = struct.unpack(">HH", data[i + 5 : i + 9])
            return width, height
        i += 2 + int.from_bytes(data[i + 2 : i + 4], "big")
    return None, None


def image_tokens(width: int | None, height: int | None) -> int:
    """About what the model spends on a picture this size (the most, when
    the size is unknown)."""
    if not width or not height:
        return MAX_IMAGE_TOKENS
    tokens = -(-width // PIXELS_PER_TOKEN) * -(-height // PIXELS_PER_TOKEN)
    return max(MIN_IMAGE_TOKENS, min(MAX_IMAGE_TOKENS, tokens))


def data_url(mime: str, data: bytes) -> str:
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def too_big(info: ImageInfo) -> str | None:
    """Why a picture this size isn't shown (None: it's fine)."""
    if not info.width or not info.height:
        return "its size can't be read"
    if max(info.width, info.height) > MAX_IMAGE_SIDE:
        return (
            f"it is {info.width}x{info.height} (the most is {MAX_IMAGE_SIDE} on a side)"
        )
    if info.width * info.height > MAX_IMAGE_PIXELS:
        return (
            f"it is {info.width}x{info.height}, {info.width * info.height // 1_000_000} "
            f"megapixels (the most is {MAX_IMAGE_PIXELS // 1_000_000})"
        )
    return None


# url_tokens' answers, by picture_key: numbers only (keyed by the URL
# itself, the cache kept whole pictures alive).
_TOKENS: OrderedDict[tuple[int, int], int] = OrderedDict()
_TOKENS_KEPT = 4096
_TOKENS_LOCK = threading.Lock()


def url_tokens(url: str) -> int:
    """`image_tokens` for a data: URL, from its first bytes: PNG, GIF and
    WebP keep their size in the first few, a JPEG after its metadata (the
    first 64 KB are read; past that it counts as the most). Remembered: the
    same picture is counted every turn."""
    key = picture_key(url)
    with _TOKENS_LOCK:  # (sessions count on their own threads)
        if (known := _TOKENS.get(key)) is not None:
            _TOKENS.move_to_end(key)
            return known
    tokens = _url_tokens(url)
    with _TOKENS_LOCK:
        _TOKENS[key] = tokens
        if len(_TOKENS) > _TOKENS_KEPT:
            _TOKENS.popitem(last=False)
    return tokens


def picture_key(url: str) -> tuple[int, int]:
    """A picture's key: cheap, as a str caches its hash (the same URL object
    rides along in an agent's history turn after turn)."""
    return hash(url), len(url)


def _url_tokens(url: str) -> int:
    data = url.partition(",")[2]
    head = data[:64] if data.startswith(("iVBOR", "R0lG", "UklG")) else data[:87384]
    try:
        info = image_info(base64.b64decode(head[: len(head) // 4 * 4]))
    except ValueError:
        info = None
    return image_tokens(info.width, info.height) if info else MAX_IMAGE_TOKENS


def _is_picture(part: Any) -> bool:
    return isinstance(part, dict) and part.get("type") == "image_url"


def has_pictures(messages: list[dict[str, Any]]) -> bool:
    return any(
        isinstance(m.get("content"), list) and any(_is_picture(p) for p in m["content"])
        for m in messages
    )


def picture_urls(messages: list[dict[str, Any]]) -> list[str]:
    return [
        str((p.get("image_url") or {}).get("url", ""))
        for m in messages
        if isinstance(m.get("content"), list)
        for p in m["content"]
        if _is_picture(p)
    ]


def without_pictures(
    messages: list[dict[str, Any]],
    note_for: Callable[[str], str | None] = lambda _url: PICTURE_NOT_SHOWN,
) -> list[dict[str, Any]]:
    """The messages with the pictures `note_for` gives a note for replaced
    by it (None: the picture stays). A message left with no picture gets
    plain text content (a server that takes no pictures may take no parts
    in a tool reply either). A new list; the messages given, and any message
    with nothing replaced, are left as they are."""
    out = []
    for m in messages:
        content = m.get("content")
        if not isinstance(content, list) or not any(_is_picture(p) for p in content):
            out.append(m)
            continue
        parts, changed = [], False
        for p in content:
            if _is_picture(p):
                note = note_for(str((p.get("image_url") or {}).get("url", "")))
                if note is not None:
                    parts.append({"type": "text", "text": note})
                    changed = True
                    continue
            parts.append(p)
        if not changed:
            out.append(m)
        elif any(_is_picture(p) for p in parts):
            out.append({**m, "content": parts})
        else:
            out.append({**m, "content": "\n".join(part_text(p) for p in parts)})
    return out


def keep_newest_pictures(
    messages: list[dict[str, Any]], limit: int, note: str
) -> list[dict[str, Any]]:
    """The messages with only their newest `limit` pictures -- by position:
    the same picture viewed twice is two -- the older ones replaced by
    `note`."""
    keep: set[tuple[int, int]] = set()
    for i in range(len(messages) - 1, -1, -1):
        content = messages[i].get("content")
        if not isinstance(content, list):
            continue
        for j in range(len(content) - 1, -1, -1):
            if len(keep) < limit and _is_picture(content[j]):
                keep.add((i, j))
    out = []
    for i, m in enumerate(messages):
        content = m.get("content")
        if not isinstance(content, list) or not any(_is_picture(p) for p in content):
            out.append(m)
            continue
        parts = [
            p
            if not _is_picture(p) or (i, j) in keep
            else {"type": "text", "text": note}
            for j, p in enumerate(content)
        ]
        if any(_is_picture(p) for p in parts):
            out.append({**m, "content": parts})
        else:
            out.append({**m, "content": "\n".join(part_text(p) for p in parts)})
    return out


def tiny_png() -> str:
    """A small, plain picture any server that takes pictures can read (as a
    data: URL): the check of whether a model takes pictures at all. 64
    pixels a side: smaller than a vision model's patch grid, some servers
    refuse a picture (16x16 was)."""
    width = height = 64

    def chunk(kind: bytes, body: bytes) -> bytes:
        crc = zlib.crc32(kind + body) & 0xFFFFFFFF
        return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", crc)

    rows = b"".join(b"\x00" + b"\x80\x80\x80" * width for _ in range(height))
    png = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )
    return data_url("image/png", png)


def part_text(part: Any) -> str:
    """A content part as text for a transcript: an image is `[image]`, never
    its data."""
    if not isinstance(part, dict):
        return str(part)
    if part.get("type") == "image_url":
        return "[image]"
    return str(part.get("text", ""))
