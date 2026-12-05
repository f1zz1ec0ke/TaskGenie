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
from dataclasses import dataclass
from typing import Any

# Pixels per token side, and the bounds a server scales a picture into.
PIXELS_PER_TOKEN = 32
MIN_IMAGE_TOKENS = 8
MAX_IMAGE_TOKENS = 4096
# Bigger files are refused (the agent is told to take a smaller one): the
# picture is resent with every request until the history is compacted.
MAX_IMAGE_BYTES = 8 * 1024 * 1024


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


def image_info(data: bytes) -> ImageInfo | None:
    """The kind and size of a PNG, JPEG, GIF or WebP file; None for anything
    else (an SVG, a PDF, text)."""
    if data.startswith(b"\x89PNG\r\n\x1a\n") and len(data) >= 24:
        width, height = struct.unpack(">II", data[16:24])
        return ImageInfo("image/png", width, height)
    if data[:6] in (b"GIF87a", b"GIF89a") and len(data) >= 10:
        width, height = struct.unpack("<HH", data[6:10])
        return ImageInfo("image/gif", width, height)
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


def url_tokens(url: str) -> int:
    """`image_tokens` for a data: URL, from the header alone (PNG, GIF and
    WebP keep their size in the first bytes; a JPEG counts as the most)."""
    head = url.partition(",")[2][:64]
    try:
        info = image_info(base64.b64decode(head[: len(head) // 4 * 4]))
    except ValueError:
        info = None
    return image_tokens(info.width, info.height) if info else MAX_IMAGE_TOKENS


def part_text(part: Any) -> str:
    """A content part as text for a transcript: an image is `[image]`, never
    its data."""
    if not isinstance(part, dict):
        return str(part)
    if part.get("type") == "image_url":
        return "[image]"
    return str(part.get("text", ""))
