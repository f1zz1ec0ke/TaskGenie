from __future__ import annotations

import asyncio
import importlib
import logging
import random
import re
import threading
import time
import uuid
import weakref
from collections.abc import Awaitable, Callable
from typing import Any

from openai import (
    APIConnectionError,
    APIError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    BadRequestError,
    ConflictError,
    InternalServerError,
    NotFoundError,
    RateLimitError,
    Timeout,
    UnprocessableEntityError,
)

from taskgenie.config import CONFIG
from taskgenie.context import count_tokens, count_tool_tokens
from taskgenie.events import BUS, SESSION_ID, Event
from taskgenie.images import (
    PICTURE_EARLIER,
    PICTURE_NOT_READ,
    PICTURE_NOT_SHOWN,
    has_pictures,
    keep_newest_pictures,
    picture_key,
    picture_urls,
    tiny_png,
    without_pictures,
)
from taskgenie.scheduler import Lane, SlotScheduler
from taskgenie.settings import SETTINGS

logger = logging.getLogger(__name__)


def _transport_errors() -> tuple[type[BaseException], ...]:
    """The HTTP library's own errors for a connection dropping mid-stream:
    the openai SDK only wraps errors raised while sending the request, not
    while iterating a streamed response. (Newer SDKs use httpx2: with only
    httpx's class here, a dropped stream ended the agent's run.)"""
    found = []
    for name in ("httpx2", "httpx"):
        try:
            found.append(importlib.import_module(name).TransportError)
        except (ImportError, AttributeError):
            continue
    return tuple(found)


# How much of a server's error is shown (logs, the UI, an agent's error
# result): a plain-text body can be a whole web page.
_ERROR_SHOWN_CHARS = 600
# Where servers put an error's words. Only these: a FastAPI server's 422
# carries the refused request too (`input`), and the agent's own history
# mustn't be read as the server's reason.
_ERROR_KEYS = ("error", "message", "detail", "msg", "type", "code")


def _body_words(body: Any) -> list[str]:
    """What an error's body says: `{"error": "text"}` (LM Studio),
    `{"detail": ...}` (FastAPI servers), plain text, or the usual
    `{"message", "type", "code"}` (the SDK has unwrapped its `error`)."""
    if isinstance(body, str):
        return [body.strip()]
    if isinstance(body, list):
        return [words for item in body for words in _body_words(item)]
    if isinstance(body, dict):
        return [words for key in _ERROR_KEYS for words in _body_words(body.get(key))]
    return []


def error_text(exc: BaseException) -> str:
    """All a server's error says, to tell what kind it is. str(exc) has the
    body's words only when they're at `error.message`: every other shape is
    just "Error code: 400" there."""
    text = str(exc)
    for words in _body_words([getattr(exc, a, None) for a in ("body", "code")]):
        if words not in text:
            text = f"{text} - {words}"
    return text


def _tell_all(exc: APIError) -> None:
    """Make str(exc) say what the server said, for whoever shows it."""
    text = error_text(exc)
    if len(text) > _ERROR_SHOWN_CHARS:
        text = text[:_ERROR_SHOWN_CHARS] + "..."
    exc.args = (text,)


class _ServerStreamError(Exception):
    """A server error sent inside a stream (`data: {"error": {...}}`: vLLM,
    OpenRouter, LiteLLM): the SDK raises a bare APIError for it."""

    def __init__(self, message: str, *, rate_limited: bool = False) -> None:
        super().__init__(message)
        self.rate_limited = rate_limited


# Server errors' kinds, as a stream's error event says them (in `type`, or
# -- OpenRouter -- in `code`).
_PASSING_KINDS = frozenset(
    {"server_error", "overloaded_error", "rate_limit_error", "internal_error"}
)


_TRANSIENT: tuple[type[BaseException], ...] = (
    APITimeoutError,
    APIConnectionError,
    InternalServerError,
    RateLimitError,
    _ServerStreamError,
    ConflictError,  # (409: "lock timeout"; the SDK's own retries had it too)
    *_transport_errors(),
)


def _fills_the_window(request: dict[str, Any]) -> bool:
    """Whether a "Context size has been exceeded." sent as a server error
    (llama.cpp) is about this request. Its slots can share one context: full,
    every request in it fails, the small ones too -- those go through once
    the others are done; one that takes half of it has to shrink."""
    size = count_tokens(request["messages"]) + count_tool_tokens(request.get("tools"))
    return size >= CONFIG.ctx_window_tokens // 2


def _transient(exc: BaseException, request: dict[str, Any] | None = None) -> bool:
    """Whether trying again may help. (408: the server's own timeout, which
    has no class of its own.)"""
    if (
        request is not None
        and isinstance(exc, InternalServerError)
        and is_context_length_error(exc)
    ):
        return not _fills_the_window(request)
    return isinstance(exc, _TRANSIENT) or getattr(exc, "status_code", None) == 408


def _transient_in_stream(exc: APIError, request: dict[str, Any] | None = None) -> bool:
    """Whether a bare APIError raised mid-stream is the server's passing
    trouble (a 5xx or 429 code, or such a type) -- not a refusal."""
    if isinstance(exc, APIStatusError) or _says_no_pictures(exc):
        return False
    if is_context_length_error(exc) and (request is None or _fills_the_window(request)):
        return False
    body = exc.body if isinstance(exc.body, dict) else {}
    code = getattr(exc, "code", None) or body.get("code")
    try:
        number = int(str(code))
    except ValueError:
        number = 0
    kind = str(body.get("type") or getattr(exc, "type", "") or "").lower()
    return (
        number == 429
        or number >= 500
        or kind in _PASSING_KINDS
        or str(code).lower() in _PASSING_KINDS
    )


def _rate_limited_in_stream(exc: APIError) -> bool:
    body = exc.body if isinstance(exc.body, dict) else {}
    code = str(getattr(exc, "code", None) or body.get("code") or "").lower()
    kind = str(body.get("type") or getattr(exc, "type", "") or "").lower()
    return code in ("429", "rate_limit_error") or kind == "rate_limit_error"


def _too_large(exc: BaseException) -> bool:
    """A 429 no wait cures: the request alone is over the per-minute limit
    (OpenAI: "Request too large ... must be reduced")."""
    text = error_text(exc).lower()
    return "request too large" in text or "must be reduced" in text


def _retry_after(exc: BaseException) -> float | None:
    """Seconds a 429 says to wait (its Retry-After header), if it says."""
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    try:
        return max(0.0, float(headers.get("retry-after", "")))
    except ValueError:
        return None


# Match real provider error wordings tightly; substring matches on
# "context length" or "context window" were too broad and fired on noise
# strings like "context length cache hit 0%".
_CTX_LIMIT_RE = re.compile(
    r"(?:"
    r"context[_ ]length[_ ]exceeded"
    r"|maximum (?:context|input) (?:length|window)"
    r"|context (?:window|length|size)[^.]{0,40}(?:exceed|too (?:long|large|many))"
    r"|exceeds? (?:the )?(?:maximum |max |available )?(?:context|input)"
    r"|exceed_context_size"  # llama.cpp server's error type
    r"|longer than the maximum model length"  # vLLM's
    r"|greater than the context (?:length|size|window)"  # LM Studio
    r"|context length of only \d+ tokens"  # LM Studio
    r"|too many (?:input |prompt )?tokens"
    r"|(?:input|prompt) is too long"
    r")",
    re.IGNORECASE,
)


# Words a server's error uses when it's pictures it can't take.
_PICTURE_WORDS = ("image", "vision", "multimodal", "mmproj", "picture")
_NOT_SUPPORTED = ("not support", "unsupported", "only supported", "mmproj", "no vision")


def _says_no_pictures(exc: BaseException) -> bool:
    """A refusal that says the model takes no pictures at all ("image input
    is not supported", "no mmproj loaded"): not just a 400."""
    text = error_text(exc).lower()
    return any(w in text for w in _PICTURE_WORDS) and any(
        w in text for w in _NOT_SUPPORTED
    )


# "At most 1 image(s) may be provided in one request" (vLLM's
# limit_mm_per_prompt), "too many images": a limit per request.
_PICTURE_LIMIT_RE = re.compile(
    r"at most (\d+) (?:image|picture)|(?:only|up to) (\d+) (?:image|picture)s? "
    r"(?:per|in one|in a) (?:request|prompt|message)",
    re.IGNORECASE,
)


def _picture_limit(exc: BaseException) -> int | None:
    """How many pictures a request may carry, if the refusal says (one that
    doesn't may be about one unreadable picture: learned as a limit, it
    left every agent one picture for good)."""
    m = _PICTURE_LIMIT_RE.search(error_text(exc))
    return int(m.group(1) or m.group(2)) if m else None


# Reaching the server takes a moment or fails: with the request timeout (made
# for a slow reply) on the connection too, a machine that's off or asleep held
# a slot for ten minutes before anyone was told.
_CONNECT_TIMEOUT_SECONDS = 10.0

# A call the server keeps answering with an error while others go through
# stops after this many.
_ALONE_FAILURES = 3
# How many times a call's retry window may start over after a recovery
# (each time it fails again): a request that never works -- the server
# crashing on it, its stream dropping -- still stops.
_MAX_TROUBLES = 4


def _out_of_quota(exc: BaseException) -> bool:
    """A 429 that waiting doesn't cure: the account is out of quota."""
    text = error_text(exc).lower()
    return isinstance(exc, RateLimitError) and (
        "insufficient_quota" in text or "exceeded your current quota" in text
    )


# A refusal for prompt + max_tokens over the window that says the prompt's
# real size: (window, prompt) --
# - vLLM (older): "This model's maximum context length is 32768 tokens.
#   However, you requested 33000 tokens (21000 in the messages, 12000 in the
#   completion)";
# - vLLM (0.8 on): "... This model's maximum context length is 32768 tokens
#   and your request has 21000 input tokens (12000 > 32768 - 21000)";
# - SGLang: "... exceeds the model's maximum context length of 32768 tokens.
#   You requested a total of 33000 tokens: 21000 tokens from the input
#   messages and 12000 tokens for the completion".
_REQUESTED_RES = (
    re.compile(
        r"maximum context length is (\d+) tokens.*?\((\d+) in the messages", re.DOTALL
    ),
    re.compile(
        r"maximum context length is (\d+) tokens and your request has (\d+) input"
    ),
    re.compile(
        r"maximum context length of (\d+) tokens.*?(\d+) tokens from the input",
        re.DOTALL,
    ),
)


def _room_for_reply(exc: BaseException) -> int | None:
    """From a refusal for prompt + max_tokens over the window: the tokens
    the reply can have (None if it doesn't say)."""
    for pattern in _REQUESTED_RES:
        m = pattern.search(error_text(exc))
        if m is not None:
            return int(m.group(1)) - int(m.group(2)) - 16
    return None


def _refuses_temperature(exc: BaseException) -> bool:
    """A model that takes no temperature (OpenAI's reasoning models: "only
    the default (1) value is supported")."""
    text = error_text(exc).lower()
    return "temperature" in text and any(
        w in text
        for w in ("unsupported", "not support", "only the default", "does not support")
    )


def _refuses_pictures(exc: BaseException) -> bool:
    """Whether a refused request could be refused for its picture: any
    400 / 422 but a context overflow, a refusal inside a stream that speaks
    of pictures (it has no status), or a server error saying it doesn't
    support images (other server errors stay retryable: an image encoder
    out of memory for a while, say)."""
    if isinstance(exc, (BadRequestError, UnprocessableEntityError)):
        return not is_context_length_error(exc)
    if isinstance(exc, APIStatusError):
        return _says_no_pictures(exc)
    if type(exc) is APIError:  # (what the SDK raises for one in a stream)
        text = error_text(exc).lower()
        return any(w in text for w in _PICTURE_WORDS) and not is_context_length_error(
            exc
        )
    return False


def _model_gone(exc: APIStatusError) -> bool:
    """The server doesn't have the model the request named (any more)."""
    return isinstance(exc, NotFoundError) or "model_not_found" in error_text(exc)


def is_context_length_error(exc: Exception) -> bool:
    """True if `exc` looks like a context-window-exceeded error from any
    OpenAI-compatible or Anthropic provider. Errs on the side of saying
    no -- a false negative just falls through to normal error reporting;
    a false positive triggers an unnecessary compact+retry.

    Used by the agent loop (force-compact and retry) and the Archivist
    (retry the summary request with per-message excerpts)."""
    # (The words, wherever the server puts them, with its type and code:
    # OpenAI's code is "context_length_exceeded", the llama.cpp server's
    # type "exceed_context_size_error"; Anthropic's only the message.)
    return bool(_CTX_LIMIT_RE.search(error_text(exc)))


def coalesce_user_turns(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Merge runs of adjacent plain-text `user` messages into one.

    The history legitimately produces back-to-back user turns: the
    Archivist splices its summary right after the original task, and
    `/reset` appends a notice that the next follow-up lands behind. Some
    local chat templates enforce strict user/assistant alternation and
    reject that shape outright. Merging is semantically lossless, so we do
    it at the API boundary and leave the stored history untouched.

    Only messages whose keys are exactly {role, content} with string
    content are merged; anything richer (multi-part content, names) is
    passed through as-is.
    """
    out: list[dict[str, Any]] = []
    for msg in messages:
        prev: dict[str, Any] = out[-1] if out else {}
        if (
            prev
            and msg.get("role") == "user"
            and prev.get("role") == "user"
            and set(msg) == {"role", "content"}
            and set(prev) == {"role", "content"}
            and isinstance(msg["content"], str)
            and isinstance(prev["content"], str)
        ):
            out[-1] = {
                "role": "user",
                "content": f"{prev['content']}\n\n{msg['content']}",
            }
        else:
            out.append(msg)
    return out


WaitCallback = Callable[[bool], None]
"""Hears whether a call only waits (True) or its request is out (False)."""


def _unheard(waits: bool) -> None:
    pass


DeltaCallback = Callable[[dict[str, Any]], None]
"""Receives streaming deltas, one dict per piece:
  {"type": "reset"}                                -- (re)starting a request
  {"type": "content", "text": str}                 -- visible reply text
  {"type": "reasoning", "text": str}               -- model "thinking" text
  {"type": "tool_name", "index": int, "name": str} -- a tool call begins
  {"type": "tool_args", "index": int, "text": str} -- tool-call argument JSON
"""


def _new_call_id() -> str:
    return f"call_{uuid.uuid4().hex[:24]}"


_REASONING_FIELDS = ("reasoning_content", "reasoning")


def _reasoning_field(obj: Any) -> str | None:
    """The field a message or delta carries reasoning text in, if any.
    LM Studio, vLLM and DeepSeek use `reasoning_content`; some llama.cpp
    builds and OpenRouter use `reasoning`. The agent sends reasoning back
    under the same name (see Agent._build_assistant_message)."""
    for attr in _REASONING_FIELDS:
        val = getattr(obj, attr, None)
        if isinstance(val, str) and val:
            return attr
    return None


def _reasoning_of(obj: Any) -> str | None:
    """Reasoning text on a message or delta, if the server sends any."""
    field = _reasoning_field(obj)
    return getattr(obj, field) if field else None


class _StreamAccumulator:
    """Rebuilds a complete chat response from streamed chunks, forwarding
    each piece to `on_delta` as it arrives.

    Tool calls arrive as fragments keyed by `index`: the id and name come
    once (usually first), the JSON arguments in pieces. Some servers omit
    `index` or the id; both are tolerated.
    """

    def __init__(self, on_delta: DeltaCallback) -> None:
        self._on_delta = on_delta
        self._warned = False
        self.content: list[str] = []
        self.reasoning: list[str] = []
        self.reasoning_key: str | None = None
        self.calls: dict[int, dict[str, Any]] = {}
        # Call id -> its slot, and each index's current slot: a server that
        # sent two calls at one index (or none) merged them into one.
        self._by_id: dict[str, int] = {}
        self._current: dict[int, int] = {}
        self.finish_reason: str | None = None
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.cached_tokens = 0

    def emit(self, delta: dict[str, Any]) -> None:
        # A bug in a live-view consumer must never cost the agent its turn.
        try:
            self._on_delta(delta)
        except Exception:
            if not self._warned:
                self._warned = True
                logger.warning("live delta consumer raised", exc_info=True)

    def feed(self, chunk: Any) -> None:
        usage = getattr(chunk, "usage", None)
        if usage is not None:
            self.prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
            self.completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        cached = _cached_tokens(chunk)
        if cached:
            self.cached_tokens = cached
        for choice in getattr(chunk, "choices", None) or []:
            if getattr(choice, "index", 0) not in (0, None):
                continue  # n>1 isn't used; ignore extra choices
            delta = getattr(choice, "delta", None)
            if delta is not None:
                self._feed_delta(delta)
            if getattr(choice, "finish_reason", None):
                self.finish_reason = choice.finish_reason

    def _feed_delta(self, delta: Any) -> None:
        text = getattr(delta, "content", None)
        if isinstance(text, str) and text:
            self.content.append(text)
            self.emit({"type": "content", "text": text})
        field = _reasoning_field(delta)
        if field:
            reasoning = getattr(delta, field)
            self.reasoning_key = self.reasoning_key or field
            self.reasoning.append(reasoning)
            self.emit({"type": "reasoning", "text": reasoning})
        for tc in getattr(delta, "tool_calls", None) or []:
            index = self._slot_for(getattr(tc, "index", None), getattr(tc, "id", None))
            slot = self.calls[index]
            fn = getattr(tc, "function", None)
            if fn is None:
                continue
            name = getattr(fn, "name", None)
            if name and not slot["name"]:
                slot["name"] = name
                self.emit({"type": "tool_name", "index": index, "name": name})
            args = getattr(fn, "arguments", None)
            if args:
                slot["args"].append(args)
                self.emit({"type": "tool_args", "index": index, "text": args})

    def _slot_for(self, index: int | None, call_id: str | None) -> int:
        """The slot a tool-call fragment belongs to: its id's, if known; else
        the one its index (or, without one, the last) is filling -- unless
        that one already has another id: a new call."""
        if call_id and call_id in self._by_id:
            key = self._by_id[call_id]
        else:
            if index is not None:
                key_or_none = self._current.get(index)
            else:
                key_or_none = max(self.calls) if self.calls else None
            if key_or_none is not None and not (
                call_id and self.calls[key_or_none]["id"]
            ):
                key = key_or_none
            else:
                key = len(self.calls)
                self.calls[key] = {"id": None, "name": "", "args": []}
            if call_id:
                self.calls[key]["id"] = call_id
                self._by_id[call_id] = key
        if index is not None:
            self._current[index] = key
        return key

    def result(self) -> dict[str, Any]:
        tool_calls = []
        for index in sorted(self.calls):
            slot = self.calls[index]
            if not slot["name"]:
                logger.warning("dropping streamed tool call %s with no name", index)
                continue
            tool_calls.append(
                {
                    "id": slot["id"] or _new_call_id(),
                    "name": slot["name"],
                    "arguments": "".join(slot["args"]),
                }
            )
        return {
            "content": "".join(self.content),
            "reasoning": "".join(self.reasoning),
            "reasoning_key": self.reasoning_key,
            "tool_calls": tool_calls,
            "finish_reason": self.finish_reason,
            "usage": {
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "cached_tokens": min(self.cached_tokens, self.prompt_tokens),
            },
        }


def _parse_completion(resp: Any) -> dict[str, Any]:
    """Shape a non-streaming completion like `_StreamAccumulator.result`."""
    choice = resp.choices[0]
    msg = choice.message
    usage = getattr(resp, "usage", None)
    return {
        "content": msg.content or "",
        "reasoning": _reasoning_of(msg) or "",
        "reasoning_key": _reasoning_field(msg),
        "tool_calls": [
            {
                "id": tc.id or _new_call_id(),
                "name": tc.function.name,
                "arguments": tc.function.arguments,
            }
            for tc in (msg.tool_calls or [])
        ],
        "finish_reason": choice.finish_reason,
        "usage": {
            "prompt_tokens": int(getattr(usage, "prompt_tokens", 0) or 0),
            "completion_tokens": int(getattr(usage, "completion_tokens", 0) or 0),
            "cached_tokens": _cached_tokens(resp),
        },
    }


def _cached_tokens(resp: Any) -> int:
    """Prompt tokens the server read from its cache, when it says: the
    OpenAI field `usage.prompt_tokens_details.cached_tokens` (vLLM and
    recent llama.cpp send it too), or llama.cpp's `timings.cache_n`. 0 if
    it doesn't say."""
    usage = getattr(resp, "usage", None)
    details = getattr(usage, "prompt_tokens_details", None) if usage else None
    value = (
        details.get("cached_tokens")
        if isinstance(details, dict)
        else getattr(details, "cached_tokens", None)
    )
    if not value:
        extra = getattr(resp, "model_extra", None) or {}
        timings = extra.get("timings") if isinstance(extra, dict) else None
        if isinstance(timings, dict):
            value = timings.get("cache_n")
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def _conversation_id(name: str | None) -> str | None:
    """`session/name`: one id per agent conversation, unique across
    sessions (agent ids are only unique within one)."""
    if not name:
        return None
    session = SESSION_ID.get()
    return f"{session}/{name}" if session else name


class ModelServerDown(RuntimeError):
    """The model server stayed down past TASKGENIE_LLM_RETRY_SECONDS."""


class _EndpointDown(Exception):  # (a signal, not an error)
    """The endpoint went down while a call waited for its slot."""


class _SettingsChanged(Exception):  # (a signal, not an error)
    """The settings a request was made with changed before it was answered:
    it's made again, with the ones there are now."""


# The settings a request, or the client that sends it, is made with.
_REQUEST_SETTINGS = {
    "base_url",
    "api_key",
    "model",
    "ceo_model",
    "manager_model",
    "worker_model",
    "temperature",
    "max_output_tokens",
    "conversation_field",
    "ctx_window_tokens",
    "request_timeout_seconds",
}


class _Endpoint:
    """Whether the model server is answering, shared by every session's
    calls (each on its own thread). Healthy: everyone goes. After a
    transient failure it's down: one call at a time probes it, after a
    backoff growing to _PROBE_MAX_SECONDS; the others wait for it."""

    _PROBE_MAX_SECONDS = 30.0

    def __init__(self, scheduler: SlotScheduler) -> None:
        self._lock = threading.Lock()
        self._scheduler = scheduler
        self.down_since: float | None = None  # wall clock, for the UI
        self._failures = 0
        self._next_probe = 0.0
        self._prober: object | None = None
        # What the last failure said (text: the exception itself, raised
        # again by every caller that gave up, collected each one's frames --
        # and their histories -- and kept them alive).
        self._last_error = ""
        # When a call last went through (monotonic).
        self.last_success = 0.0

    def wait_for(self, caller: object) -> float:
        """0: go ahead (healthy, or `caller` is the probe). Otherwise how
        long to wait before asking again."""
        with self._lock:
            if self.down_since is None or self._prober is caller:
                return 0.0
            now = time.monotonic()
            if self._prober is None and now >= self._next_probe:
                self._prober = caller
                return 0.0
            return min(1.0, max(0.1, self._next_probe - now))

    def succeeded(self, caller: object) -> None:
        with self._lock:
            self.last_success = time.monotonic()
            self._last_error = ""
            was_down = self.down_since is not None
            self.down_since = None
            self._failures = 0
            self._prober = None
            if was_down:
                self._show_outage(None)
        if was_down:
            logger.warning("the model server is answering again")

    def answering(self, caller: object) -> None:
        """`caller`'s stream has started: the server is back -- for every
        waiting call now (not when this reply ends). The backoff stays as it
        was until a call finishes (`succeeded`): a server whose streams all
        start and then fail is probed less and less often, not every 2 s."""
        with self._lock:
            self.last_success = time.monotonic()
            was_down = self.down_since is not None
            self.down_since = None
            if self._prober is caller:
                self._prober = None
            if was_down:
                self._show_outage(None)
        if was_down:
            logger.warning("the model server is answering again")

    def failed(self, caller: object, error: BaseException) -> None:
        with self._lock:
            self._last_error = f"{type(error).__name__}: {error}"[:500]
            started = self.down_since is None
            # The backoff grows with failed probes only: calls that were
            # already in flight when it went down fail together, and count
            # as one failure.
            if started or self._prober is caller:
                self._failures += 1
                backoff = min(self._PROBE_MAX_SECONDS, 2.0 ** min(self._failures, 6))
                self._next_probe = time.monotonic() + backoff + random.uniform(0, 0.5)
            if self._prober is caller:
                self._prober = None
            if started:
                self.down_since = time.time()
            info = {
                "since": self.down_since,
                "error": f"{type(error).__name__}: {error}"[:300],
                "failures": self._failures,
            }
            self._show_outage(info)
        if started:
            logger.warning("the model server isn't answering: %s", info["error"])

    def _show_outage(self, info: dict[str, Any] | None) -> None:
        """Tell the queue (the UI's banner). With the lock held: two threads
        that set it after letting go could do so the wrong way round, and
        leave the banner up, or down, until the next outage."""
        self._scheduler.set_outage(info)

    def release(self, caller: object) -> None:
        """`caller` stopped (cancelled, a non-transient error): if it was
        the probe, another call may probe."""
        with self._lock:
            if self._prober is caller:
                self._prober = None

    def reset(self) -> None:
        """Another server from now on: nobody waits for the old one."""
        with self._lock:
            self.down_since = self._prober = None
            self._failures, self._next_probe, self._last_error = 0, 0.0, ""
            self._show_outage(None)

    def give_up(self) -> BaseException:
        """A new error for each caller that gives up."""
        with self._lock:
            last = self._last_error
        return ModelServerDown(
            f"the model server didn't answer for {CONFIG.llm_retry_seconds}s"
            + (f" ({last})" if last else "")
        )


class LMStudioClient:
    """Async wrapper around an OpenAI-compatible endpoint with retry, and
    TaskGenie's own queue in front of it (`scheduler`): never more requests
    in flight than the server has slots, and the order decided here --
    leads before workers -- rather than by the server's arrival queue."""

    def __init__(self) -> None:
        # One HTTP client per event loop: each session runs on its own, and
        # a client's connection pool belongs to the loop that first used it.
        self._clients: weakref.WeakKeyDictionary[
            asyncio.AbstractEventLoop, AsyncOpenAI
        ] = weakref.WeakKeyDictionary()
        self._clients_lock = threading.Lock()
        self._making: weakref.WeakKeyDictionary[
            asyncio.AbstractEventLoop, asyncio.Task[AsyncOpenAI]
        ] = weakref.WeakKeyDictionary()
        # Clients made with settings that have changed since: calls may still
        # be using them, so they're closed with their loop's session.
        self._retired: weakref.WeakKeyDictionary[
            asyncio.AbstractEventLoop, list[AsyncOpenAI]
        ] = weakref.WeakKeyDictionary()
        # Goes up when what requests are made with changes (Settings).
        self._revision = 0
        self._model: str | None = CONFIG.model or None
        self._detected = False  # `_model` is what the server listed
        self.scheduler = SlotScheduler(
            CONFIG.max_concurrent_llm,
            reserved=CONFIG.reserved_priority_slots,
            system_cap=CONFIG.max_concurrent_system_llm,
        )
        self.endpoint = _Endpoint(self.scheduler)
        self._forget_server()

    def _forget_server(self) -> None:
        """What this server, and its models, were found to take: nothing yet."""
        # Whether to ask for token usage on streamed replies
        # (`stream_options.include_usage`). Flipped off the first time a
        # server rejects the option.
        self._stream_usage = True
        # Whether this server ends its streamed replies with a finish_reason
        # (seen once): then one without was cut off on the way.
        self._says_finish = False
        # Pictures (see chat()): models that don't take them, and pictures
        # a server couldn't read though its model takes others (by
        # images.picture_key) -- from then on left out of requests, the
        # same way each time, so caches still match. And the pictures
        # requests have carried fine.
        self.no_pictures: set[str] = set()
        # Per model: the most pictures a request may carry (a server's limit,
        # learned from a refusal); models that take no temperature.
        self._picture_limits: dict[str, int] = {}
        self._no_temperature: set[str] = set()
        self._bad_pictures: set[tuple[int, int]] = set()
        self._good_pictures: set[tuple[int, int]] = set()

    def settings_changed(self, changed: set[str]) -> None:
        """CONFIG has new values (Settings), maybe while sessions run: the
        queue's limits, and the server, key and models calls go out with --
        the ones waiting now too (`chat`). Replies being written are
        finished as they were asked for."""
        if changed & _REQUEST_SETTINGS:
            self._requests_changed(changed)
        # (After that: it may let calls go that were made before.)
        self.scheduler.resize(
            CONFIG.max_concurrent_llm,
            CONFIG.reserved_priority_slots,
            CONFIG.max_concurrent_system_llm,
        )

    def _requests_changed(self, changed: set[str]) -> None:
        with self._clients_lock:
            self._revision += 1
            if changed & {"base_url", "api_key", "request_timeout_seconds"}:
                for loop, client in list(self._clients.items()):
                    self._retired.setdefault(loop, []).append(client)
                self._clients.clear()
                self._making.clear()
            if changed & {"base_url", "api_key", "model"}:
                self._model, self._detected = CONFIG.model or None, False
            if "base_url" in changed:
                self._forget_server()
        if changed & {"base_url", "api_key"}:
            self.endpoint.reset()

    async def _loop_client(self) -> AsyncOpenAI:
        """This loop's client. Built in a thread the first time (once, however
        many agents ask at once): building one loads the system's
        certificates, half a second on Windows, which would stall every
        agent of the session."""
        loop = asyncio.get_running_loop()
        while True:
            with self._clients_lock:
                client = self._clients.get(loop)
                if client is not None:
                    return client
                making = self._making.get(loop)
                if making is None:
                    making = self._making[loop] = loop.create_task(
                        asyncio.to_thread(self._make_client)
                    )
            # Shielded: a caller that's cancelled mustn't cancel it for the rest.
            made = await asyncio.shield(making)
            with self._clients_lock:
                if self._clients.get(loop) is None and self._making.get(loop) is making:
                    self._clients[loop] = made
                    del self._making[loop]
            # (Not there: the settings changed while it was made.)

    def _make_client(self) -> AsyncOpenAI:
        # No retries inside the SDK: `chat` retries itself, outside the
        # model slot (the SDK's own would re-send while holding it).
        with SETTINGS.lock:  # a key only goes to its own server
            base_url, api_key = CONFIG.base_url, CONFIG.api_key
        return AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
            max_retries=0,
            timeout=Timeout(
                CONFIG.request_timeout_seconds,
                connect=min(_CONNECT_TIMEOUT_SECONDS, CONFIG.request_timeout_seconds),
            ),
        )

    async def close_loop_client(self) -> None:
        """Close this loop's HTTP clients (a session's loop is ending)."""
        loop = asyncio.get_running_loop()
        with self._clients_lock:
            clients = self._retired.pop(loop, [])
            if loop in self._clients:
                clients.append(self._clients.pop(loop))
        for client in clients:
            try:
                await client.close()
            except Exception:  # releasing connections is best-effort
                logger.debug("closing the LLM client failed", exc_info=True)

    async def list_models(self) -> list[str]:
        """What the server lists now, for the Settings page: asked once."""
        client = await self._loop_client()
        try:
            return [m.id for m in (await client.models.list(timeout=10.0)).data]
        except APIError as e:
            _tell_all(e)
            raise

    async def model_name(self) -> str:
        """The configured model, or the server's (the first it lists that
        isn't an embedding model). Asking the server waits out an outage
        like a request does (TASKGENIE_LLM_RETRY_SECONDS): the first task
        may start while the server is still loading."""
        deadline = time.monotonic() + CONFIG.llm_retry_seconds
        wait = 2.0
        caller = object()
        # (Read once: another thread may clear it, see `chat`.)
        while not (model := self._model):
            revision = self._revision
            try:
                models = await (await self._loop_client()).models.list()
            except Exception as e:
                if self._revision != revision:
                    continue  # (that was the old server, or the old key)
                if isinstance(e, APIError):
                    _tell_all(e)
                if not _transient(e):
                    raise
                # An outage like any other: the UI says so (it only showed
                # agents "thinking", for as long as this waited).
                if not isinstance(e, RateLimitError):
                    self.endpoint.failed(caller, e)
                if time.monotonic() + wait > deadline:
                    raise
                logger.warning("listing the server's models failed: %s; retrying", e)
                again = time.monotonic() + wait
                while self._revision == revision and time.monotonic() < again:
                    await asyncio.sleep(min(1.0, wait))
                wait = min(wait * 2, 30.0)
                continue
            self.endpoint.succeeded(caller)
            ids = [m.id for m in models.data]
            if not ids:
                raise RuntimeError(f"No models loaded at {CONFIG.base_url}")
            with self._clients_lock:
                if self._revision != revision:
                    continue  # (another server was set meanwhile: ask that one)
                self._model = next((i for i in ids if "embed" not in i.lower()), ids[0])
                self._detected = True
            logger.info(f"Auto-detected model: {self._model}")
        return model

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        lane: Lane,
        agent_id: str | None = None,
        label: str = "",
        model_override: Callable[[], str | None] | None = None,
        on_delta: DeltaCallback | None = None,
        conversation: str | None = None,
        on_wait: WaitCallback | None = None,
    ) -> dict[str, Any]:
        """A chat request, with the retries it may need: `_chat` (transient
        errors), `_chat_with_pictures`, and here, a model found by asking the
        server that it has no more (another was loaded since): the one it
        lists now, once.

        Changed settings (another server, another model) hold for the calls
        that wait, too: they're made again with those, at the place in line
        they have. So `model_override` is a function, asked each time.

        `on_wait` hears when the call starts to wait (True: in line for a
        slot, for a server that's down, before another try) and when its
        request goes out (False). Cancelled while it waits, the server never
        saw it."""
        seq = self.scheduler.new_seq()
        on_wait = on_wait or _unheard

        async def send(model: str, revision: int) -> dict[str, Any]:
            return await self._chat_with_pictures(
                model,
                messages,
                tools,
                lane=lane,
                agent_id=agent_id,
                label=label,
                on_delta=on_delta,
                conversation=conversation,
                seq=seq,  # a retry keeps its place in line
                on_wait=on_wait,
                revision=revision,
            )

        gone = ""  # the model it was sent for, and the server no longer has
        refused: APIStatusError | None = None
        while True:
            on_wait(True)
            revision = self._revision
            override = model_override() if model_override is not None else None
            try:
                model = override or await self.model_name()
                if refused is not None:
                    if model == gone:
                        raise refused
                    logger.warning(
                        "the server has no %s any more: using %s", gone, model
                    )
                return await send(model, revision)
            except _SettingsChanged:
                continue
            except APIStatusError as e:
                if self._revision != revision:
                    continue  # (refused with what was set before)
                if refused or override or not self._detected or not _model_gone(e):
                    raise
                gone, refused = model, e
                if self._model == model:  # (else another call has asked already)
                    self._model = None

    async def _chat_with_pictures(
        self,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        *,
        lane: Lane,
        agent_id: str | None,
        label: str,
        on_delta: DeltaCallback | None,
        conversation: str | None,
        seq: int,
        on_wait: WaitCallback,
        revision: int,
    ) -> dict[str, Any]:
        """`_chat`, for a server that may not take pictures. A picture
        (view_image's) stays in an agent's history: if the server refused it,
        every later request of that agent would be refused. So a request
        with pictures that's refused goes again without them; if that's
        taken, one check with a tiny known-good picture tells whether the
        model takes pictures at all (`no_pictures`: none are sent to it
        again) or couldn't read these (only they're left out from then on).
        Either way the agent's requests say a picture wasn't shown."""
        if has_pictures(messages):
            messages = without_pictures(messages, self._picture_note(model))
            if (limit := self._picture_limits.get(model)) is not None:
                messages = keep_newest_pictures(messages, limit, PICTURE_EARLIER)

        async def send(msgs: list[dict[str, Any]]) -> dict[str, Any]:
            return await self._chat(
                msgs,
                tools,
                lane=lane,
                agent_id=agent_id,
                label=label,
                model_override=model,
                on_delta=on_delta,
                conversation=conversation,
                seq=seq,
                on_wait=on_wait,
                revision=revision,
            )

        try:
            result = await send(messages)
        except APIError as e:
            if not has_pictures(messages) or not _refuses_pictures(e):
                raise
            logger.warning("the model server refused a request with a picture: %s", e)
            urls = picture_urls(messages)
            limit = _picture_limit(e)
            if limit is not None and len(urls) > limit:
                # Too many in one request: only the newest, then.
                try:
                    result = await send(
                        keep_newest_pictures(messages, limit, PICTURE_EARLIER)
                    )
                except APIError as again:
                    if isinstance(again, APIConnectionError):
                        raise
                    # Not (only) the number: on to the pictures themselves.
                else:
                    self._picture_limits[model] = limit
                    return result
            try:
                result = await send(
                    without_pictures(messages, lambda _url: PICTURE_NOT_READ)
                )
            except _SettingsChanged:
                raise
            except Exception:  # noqa: BLE001 -- any failure without the pictures: they weren't (only) it
                raise e from None
            if len(urls) > 1 and {picture_key(u) for u in urls} <= self._good_pictures:
                # Every one went through before: it's how many (a limit the
                # server didn't name). One fewer from now on -- not a refused
                # request, a retry and a check at every turn.
                self._picture_limits[model] = min(
                    self._picture_limits.get(model, len(urls)), len(urls) - 1
                )
                return result
            await self._check_pictures(model, messages, agent_id=agent_id, label=label)
            return result
        if has_pictures(messages):
            self._good_pictures.update(picture_key(u) for u in picture_urls(messages))
        return result

    def takes_pictures(self, model: str | None = None) -> bool:
        """Whether `model` (default: the configured or detected one) isn't
        known to refuse pictures."""
        return (model or self._model) not in self.no_pictures

    def _picture_note(self, model: str) -> Callable[[str], str | None]:
        def note(url: str) -> str | None:
            if model in self.no_pictures:
                return PICTURE_NOT_SHOWN
            if picture_key(url) in self._bad_pictures:
                return PICTURE_NOT_READ
            return None

        return note

    async def _check_pictures(
        self,
        model: str,
        messages: list[dict[str, Any]],
        *,
        agent_id: str | None,
        label: str,
    ) -> None:
        """A request with pictures was refused and taken without them: does
        `model` take pictures at all? One small request with a tiny picture
        any vision model reads says. If it does (or that can't be told),
        it's these pictures: the ones no request has carried fine yet (or
        else the newest) are left out from then on."""
        if model in self.no_pictures:
            return
        probe = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Reply with one word: what colour is this?",
                    },
                    {"type": "image_url", "image_url": {"url": tiny_png()}},
                ],
            }
        ]
        try:
            await self._chat(
                probe,
                lane="system",
                agent_id=agent_id,
                label=f"{label or 'Model'}: picture check",
                model_override=model,
                conversation="picture-check",
                max_tokens=16,
            )
        except APIError as e:
            # Only when it says so: any other refusal of the check (the
            # server's own trouble, a picture it found too small) can't
            # tell, and this verdict holds for the life of the process.
            if _says_no_pictures(e):
                self.no_pictures.add(model)
                BUS.publish(
                    Event(
                        "error",
                        agent_id or "llm",
                        label or "Model",
                        data={
                            "message": f"The model {model} doesn't take pictures: TaskGenie "
                            "sends it none from now on, and view_image tells its agents so "
                            "(TASKGENIE_VISION=false turns them off for good)."
                        },
                    )
                )
                return
        except Exception as e:  # noqa: BLE001 -- can't tell: treat it as these pictures
            logger.warning("the picture check failed: %s", e)
        urls = picture_urls(messages)
        # The pictures no request has carried fine. (If every one has, none
        # is blamed: one went through before, so it's readable.)
        self._bad_pictures |= {picture_key(u) for u in urls} - self._good_pictures

    async def _chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        lane: Lane,
        agent_id: str | None = None,
        label: str = "",
        model_override: str | None = None,
        on_delta: DeltaCallback | None = None,
        conversation: str | None = None,
        seq: int | None = None,
        max_tokens: int | None = None,
        on_wait: WaitCallback | None = None,
        revision: int | None = None,
    ) -> dict[str, Any]:
        """Send a chat-completion request with retry-on-transient errors.

        Returns {content, reasoning, reasoning_key (the field the server
        sent reasoning in), tool_calls, finish_reason, usage, duration_ms (all
        of it: waiting for a slot, for a server that was down, for a try that
        failed), queued_ms (waiting for a slot), answer_ms (the server at
        work on the reply)}.

        `lane` is the request's place in TaskGenie's queue (see
        `scheduler`): "ceo", "manager", "system" (the Archivist, which
        only runs when an agent's context overflowed),
        "worker" or "background" (the narrator). `agent_id` / `label` only
        say who is waiting, for the web UI. A retry keeps its place in line.

        `model_override` selects a specific model for this call. When None
        (the default), the client's configured or auto-detected model is
        used. This keeps the change backward-compatible for callers that
        don't pass it (e.g. the Archivist).

        `on_delta`, when given (and `TASKGENIE_STREAM` is on), streams the
        reply and reports each piece as it arrives -- this is what the web
        UI's live view shows. The return value is the same either way.

        `conversation` names the cache this request extends (default: the
        agent's own), sent in `TASKGENIE_CONVERSATION_FIELD` with the
        session's id in front. A request with a different prompt (the
        Archivist's, say) must name its own, or an engine that caches by id
        would replace the agent's cache with it.

        `revision`: the settings the caller chose the model by. When they've
        changed by the time it's this call's turn, or it fails,
        `_SettingsChanged`.
        """
        model = model_override or await self.model_name()
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": coalesce_user_turns(messages),
        }
        if model not in self._no_temperature:
            kwargs["temperature"] = CONFIG.temperature
        conversation_id = _conversation_id(conversation or agent_id)
        if CONFIG.conversation_field and conversation_id:
            kwargs["extra_body"] = {CONFIG.conversation_field: conversation_id}
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        limit = max_tokens if max_tokens is not None else CONFIG.max_output_tokens
        if limit > 0:
            # Prompt and reply together must fit the window: vLLM and SGLang
            # refuse a request whose max_tokens doesn't (as "maximum
            # context length": force-compacted, and with a 32K window, no
            # request went at all). Estimated fairly (count_tokens' upper
            # bound left a big Archivist request 1,024 tokens to reply in);
            # a refusal that says the real size gets an exact limit (below).
            prompt = (count_tokens(messages) + count_tool_tokens(tools)) * 3 // 4
            limit = min(limit, max(1024, CONFIG.ctx_window_tokens - prompt))
            # (OpenAI's own API wants the newer name; its reasoning models
            # refuse max_tokens.)
            key = (
                "max_completion_tokens"
                if "api.openai.com" in CONFIG.base_url
                else "max_tokens"
            )
            kwargs[key] = limit
        stream = on_delta is not None and CONFIG.stream

        logger.debug(f"LLM call: {len(messages)} messages, {len(tools or [])} tools")

        start = time.perf_counter()
        queued = 0.0
        if seq is None:
            seq = self.scheduler.new_seq()
        on_wait = on_wait or _unheard
        # Transient failures (the server restarting, reloading a model, out
        # of memory for a while) are retried for up to
        # TASKGENIE_LLM_RETRY_SECONDS: ending agents' runs on them would
        # take whole teams down with every reload. Counted from the call's
        # first trouble -- not from the call: at scale a call can queue for
        # a slot, or generate, for longer than that. While the endpoint is
        # down, one call at a time probes it and the rest wait -- holding no
        # slot, keeping their place in line.
        deadline: float | None = None
        trouble_since = 0.0  # when this call's current run of trouble began
        first_trouble = 0.0  # when its first began
        troubles = 0  # the runs of trouble this call has failed in
        own_answer = 0.0  # the endpoint's last success, when it was this call's
        rate_deadline: float | None = None
        rate_limited = 0
        probe = object()
        attempt = 0
        failed_at = 0.0
        alone = 0
        fitted = False
        call_started = time.monotonic()
        pictures = has_pictures(messages)
        progress: list[bool] = []  # (this call's stream had started)

        def out_of_time(failed: bool) -> bool:
            """Whether this call gives up: past its deadline, counted from
            this trouble -- unless the server answered since this call's
            trouble began (others' calls went through, or this one's stream
            had started): then that was over, and this is new trouble. (Kept, a blip after a recovery gave up
            calls that had waited out the first outage.) A call that fails
            in _MAX_TROUBLES runs of trouble gives up: a request that never
            works stops."""
            nonlocal deadline, trouble_since, first_trouble, troubles
            now = time.monotonic()
            recovered = progress or self.endpoint.last_success > trouble_since
            if deadline is None or recovered:
                deadline = now + CONFIG.llm_retry_seconds
                trouble_since = now
                first_trouble = first_trouble or now
                progress.clear()
                if failed:
                    troubles += 1
            # (The cap only past one whole window: a server that flaps for
            # half a minute is ridden out -- 5 short troubles gave up in 10 s.)
            capped = (
                troubles > _MAX_TROUBLES
                and now - first_trouble >= CONFIG.llm_retry_seconds
            )
            return capped or now >= deadline

        def answered() -> None:
            # The probe's stream started: the server is back -- for every
            # waiting call now, not when this reply ends (a long reply ran
            # out the others' windows while they were held back).
            nonlocal own_answer
            self.endpoint.answering(probe)
            own_answer = self.endpoint.last_success

        while True:
            on_wait(True)
            wait = self.endpoint.wait_for(probe)
            if wait:
                if out_of_time(failed=False):
                    raise self.endpoint.give_up()
                await asyncio.sleep(wait)
                continue
            try:
                async with self.scheduler.slot(
                    lane, agent_id=agent_id, label=label, seq=seq
                ) as ticket:
                    # It may have gone down while this call waited for the
                    # slot: then the slot goes back, and the call waits.
                    if self.endpoint.wait_for(probe):
                        raise _EndpointDown
                    if revision not in (None, self._revision):
                        raise _SettingsChanged
                    queued += (
                        ticket.granted_at or ticket.enqueued_at
                    ) - ticket.enqueued_at
                    progress.clear()  # (this attempt's own, not the last one's)
                    on_wait(False)
                    asked = time.perf_counter()
                    if stream:
                        assert on_delta is not None
                        result = await self._stream(
                            kwargs, on_delta, progress, answered
                        )
                    else:
                        result = _parse_completion(await self._create(kwargs))
                    result["answer_ms"] = (time.perf_counter() - asked) * 1000.0
                self.endpoint.succeeded(probe)
                break
            except _EndpointDown:
                continue
            except _SettingsChanged:
                self.endpoint.release(probe)
                raise
            except BadRequestError as e:
                self.endpoint.release(probe)
                room = _room_for_reply(e)
                key = (
                    "max_completion_tokens"
                    if "max_completion_tokens" in kwargs
                    else "max_tokens"
                )
                if room is not None and 256 <= room < kwargs.get(key, 0) and not fitted:
                    # The prompt fits; prompt + reply didn't: once more, with
                    # the room the server says there is.
                    kwargs[key] = room
                    fitted = True
                    continue
                if "temperature" not in kwargs or not _refuses_temperature(e):
                    raise
                # (OpenAI's reasoning models.) Without it, from now on.
                self._no_temperature.add(model)
                kwargs.pop("temperature")
            except Exception as e:
                if not _transient(e, kwargs):
                    self.endpoint.release(probe)
                    raise
                if revision not in (None, self._revision):
                    # (Maybe the old server's trouble: not the new one's.)
                    self.endpoint.release(probe)
                    raise _SettingsChanged from e
                if pictures and _refuses_pictures(e):
                    # A server error about the picture: not the server
                    # being down (chat() goes again without it).
                    self.endpoint.release(probe)
                    raise
                if _out_of_quota(e) or _too_large(e):
                    self.endpoint.release(probe)
                    raise  # no waiting makes a quota come back, or a request smaller
                if isinstance(e, RateLimitError) or getattr(e, "rate_limited", False):
                    # Too many requests: this call waits (as long as the
                    # server asks), others go on -- it's no outage. Its own
                    # window, from its first 429: others' calls going
                    # through mustn't keep it waiting forever.
                    self.endpoint.release(probe)
                    rate_limited += 1
                    now = time.monotonic()
                    if rate_deadline is None:
                        rate_deadline = now + CONFIG.llm_retry_seconds
                    if now >= rate_deadline:
                        raise
                    delay = _retry_after(e)
                    if delay is None:
                        delay = 2.0 ** min(rate_limited, 5)
                    delay = min(max(delay, 1.0), 60.0, max(0.0, rate_deadline - now))
                    logger.warning("rate limited: retrying in %.0fs", delay)
                    on_wait(True)
                    await asyncio.sleep(delay)
                    continue
                # The server answered with an error while others' calls went
                # through (since this one began, or last failed): it's this
                # request ("failed to parse input"), not the server. It
                # doesn't mark the server down for everyone, and it stops
                # after a few tries. (Not a dropped connection: a crash
                # drops every call at once -- that's the outage below.)
                others = self.endpoint.last_success
                if isinstance(e, (APIStatusError, _ServerStreamError)) and (
                    others > (failed_at or call_started)
                    and others != own_answer  # (its own first words aren't others')
                ):
                    alone += 1
                    self.endpoint.release(probe)
                    if alone >= _ALONE_FAILURES:
                        raise
                    failed_at = time.monotonic()
                    logger.warning("LLM call failed (this request only): %s", e)
                    on_wait(True)
                    await asyncio.sleep(min(2.0**alone, 8.0))
                    continue
                failed_at = time.monotonic()
                attempt += 1
                self.endpoint.failed(probe, e)
                logger.warning(
                    "LLM call failed (attempt %d): %s: %s", attempt, type(e).__name__, e
                )
                if out_of_time(failed=True):
                    raise
            except BaseException:
                self.endpoint.release(probe)
                raise

        result["duration_ms"] = (time.perf_counter() - start) * 1000.0
        result["queued_ms"] = queued * 1000.0
        return result

    async def _create(self, request: dict[str, Any]) -> Any:
        """The one call to the SDK's `create`. Untyped on purpose: a request
        is built here as the JSON it is, for servers that take more fields
        (and send more back) than the SDK's types know, and the reply is a
        completion or a stream depending on it."""
        client = await self._loop_client()
        create: Callable[..., Awaitable[Any]] = client.chat.completions.create
        try:
            return await create(**request)
        except APIError as e:
            _tell_all(e)
            raise

    async def _stream(
        self,
        kwargs: dict[str, Any],
        on_delta: DeltaCallback,
        progress: list[bool] | None = None,
        on_first: Callable[[], None] | None = None,
    ) -> dict[str, Any]:
        acc = _StreamAccumulator(on_delta)
        # A retry after a mid-stream failure must not leave the previous
        # attempt's partial text in the live view.
        acc.emit({"type": "reset"})
        request = dict(kwargs, stream=True)
        if self._stream_usage:
            request["stream_options"] = {"include_usage": True}
        try:
            stream = await self._create(request)
        except BadRequestError as e:
            text = error_text(e).lower()
            if "stream_options" not in request or (
                "stream_options" not in text and "include_usage" not in text
            ):
                raise
            # This server doesn't take stream_options; stream without usage.
            self._stream_usage = False
            request.pop("stream_options")
            stream = await self._create(request)
        try:
            async for chunk in stream:
                if progress is not None and not progress:
                    progress.append(True)
                    if on_first is not None:
                        on_first()
                acc.feed(chunk)
        except APIError as e:
            _tell_all(e)
            if not _transient_in_stream(e, kwargs):
                raise
            raise _ServerStreamError(
                f"the server's error mid-stream: {e}",
                rate_limited=_rate_limited_in_stream(e),
            ) from e
        finally:
            close = getattr(stream, "close", None)
            if close is not None:
                try:
                    await close()
                except Exception:  # noqa: BLE001, S110 -- releasing the HTTP response is best-effort
                    pass
        if acc.finish_reason:
            self._says_finish = True
        # Said, not refused: an agent's turn copes with half a reply (it's
        # asked to go on), and a server may have a reason not to say. Half a
        # summary would replace a whole history (archivist.py checks this).
        return dict(acc.result(), cut_short=self._says_finish and not acc.finish_reason)


LLM = LMStudioClient()
SETTINGS.on_change(LLM.settings_changed)
