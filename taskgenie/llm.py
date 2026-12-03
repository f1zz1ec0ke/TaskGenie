from __future__ import annotations

import asyncio
import logging
import random
import re
import time
from typing import Any

from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    RateLimitError,
)

from taskgenie.config import CONFIG

logger = logging.getLogger(__name__)

_TRANSIENT = (APITimeoutError, APIConnectionError, InternalServerError, RateLimitError)


# Match real provider error wordings tightly; substring matches on
# "context length" or "context window" were too broad and fired on noise
# strings like "context length cache hit 0%".
_CTX_LIMIT_RE = re.compile(
    r"(?:"
    r"context[_ ]length[_ ]exceeded"
    r"|maximum (?:context|input) (?:length|window)"
    r"|context (?:window|length)[^.]{0,40}(?:exceed|too (?:long|large|many))"
    r"|exceeds? (?:the )?(?:maximum |max )?(?:context|input)"
    r"|too many (?:input |prompt )?tokens"
    r"|(?:input|prompt) is too long"
    r")",
    re.IGNORECASE,
)


def is_context_length_error(exc: Exception) -> bool:
    """True if `exc` looks like a context-window-exceeded error from any
    OpenAI-compatible or Anthropic provider. Errs on the side of saying
    no -- a false negative just falls through to normal error reporting;
    a false positive triggers an unnecessary compact+retry.

    Used by the agent loop (force-compact and retry) and the Archivist
    (retry the summary request with per-message excerpts)."""
    code = getattr(exc, "code", "")
    if isinstance(code, str) and code == "context_length_exceeded":
        return True
    body = getattr(exc, "body", None)
    if isinstance(body, dict):
        err = body.get("error", {})
        if isinstance(err, dict):
            # OpenAI shape: error.code == "context_length_exceeded".
            if err.get("code") == "context_length_exceeded":
                return True
            # Anthropic shape: error.type == "invalid_request_error" with a
            # message about prompt length. Pair the type-check with a
            # regex match on the message so we don't false-positive on
            # other invalid_request_error variants (bad model, malformed
            # tool args, etc.).
            if err.get("type") == "invalid_request_error":
                msg = err.get("message", "")
                if isinstance(msg, str) and _CTX_LIMIT_RE.search(msg):
                    return True
    return bool(_CTX_LIMIT_RE.search(str(exc)))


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
        prev = out[-1] if out else None
        if (
            prev is not None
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


class LMStudioClient:
    """Async wrapper around an OpenAI-compatible endpoint with retry and two
    concurrency lanes: one for agent calls (so a manager fanning out N
    children can't hammer the model server) and one for harness-internal
    system calls (Archivist, narrator)."""

    def __init__(self) -> None:
        self._client = AsyncOpenAI(base_url=CONFIG.base_url, api_key=CONFIG.api_key)
        self._model: str | None = CONFIG.model or None
        self._sem = asyncio.Semaphore(CONFIG.max_concurrent_llm)
        self._system_sem = asyncio.Semaphore(CONFIG.max_concurrent_system_llm)

    async def model_name(self) -> str:
        if self._model:
            return self._model
        models = await self._client.models.list()
        if not models.data:
            raise RuntimeError(f"No models loaded at {CONFIG.base_url}")
        self._model = models.data[0].id
        logger.info(f"Auto-detected model: {self._model}")
        return self._model

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        *,
        bypass_semaphore: bool = False,
        model_override: str | None = None,
    ) -> dict[str, Any]:
        """Send a chat-completion request with retry-on-transient errors.

        `bypass_semaphore=True` routes system calls (Archivist, narrator)
        through their own lane, capped by `max_concurrent_system_llm`,
        instead of the agent lane capped by `max_concurrent_llm`. Sharing
        the agent lane would let two workers compacting at once starve real
        agent calls; skipping caps entirely would let N agents compacting
        at once flood the model server.

        `model_override` selects a specific model for this call. When None
        (the default), the client's configured or auto-detected model is
        used. This keeps the change backward-compatible for callers that
        don't pass it (e.g. the Archivist).
        """
        model = model_override or await self.model_name()
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": coalesce_user_turns(messages),
            "temperature": CONFIG.temperature,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        logger.debug(f"LLM call: {len(messages)} messages, {len(tools or [])} tools")

        last_exc: Exception | None = None
        start = time.monotonic()
        sem = self._system_sem if bypass_semaphore else self._sem
        for attempt in range(4):  # initial + 3 retries
            try:
                async with sem:
                    resp = await self._client.chat.completions.create(**kwargs)
                break
            except _TRANSIENT as e:
                last_exc = e
                logger.warning(f"LLM retry {attempt + 1}/3: {type(e).__name__}: {e}")
                if attempt == 3:
                    raise
                sleep = (2**attempt) + random.uniform(0, 0.5)
                await asyncio.sleep(sleep)
        else:  # never executed (loop breaks on success or raises on last attempt)
            raise last_exc  # type: ignore[misc]

        duration_ms = (time.monotonic() - start) * 1000.0
        choice = resp.choices[0]
        msg = choice.message
        usage = getattr(resp, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        return {
            "content": msg.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                }
                for tc in (msg.tool_calls or [])
            ],
            "finish_reason": choice.finish_reason,
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            },
            "duration_ms": duration_ms,
        }


LLM = LMStudioClient()
