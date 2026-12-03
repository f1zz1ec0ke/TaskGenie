"""A scripted, OpenAI-compatible model server for demos and end-to-end tests.

Lets you watch the web UI work without spending tokens:

    python scripts/demo_llm.py --port 9123 &
    TASKGENIE_BASE_URL=http://127.0.0.1:9123/v1 TASKGENIE_MODEL=demo \\
        taskgenie "Build a small physics game"

It plays a small company: the CEO hires two departments, each manager hires
doers plus a reviewer, workers "think" (streamed reasoning), write files to
the workspace and report back, and the CEO writes a final report. Replies
stream token by token so the live view has something to show. Agents that
receive a message from you (web UI) acknowledge it on their next turn.

Options:
  --speed F   playback speed multiplier (default 1.0; 0 = no delays)
  --ask       the CEO asks you a question before starting
  --no-usage  reject `stream_options` like some servers do (tests fallback)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import time
import uuid
from typing import Any

from aiohttp import web

DEPARTMENTS = {
    "EngineManager": {
        "charter": "Own the game engine: physics, rendering and input.",
        "doers": {
            "PhysicsWorker": ("src/physics.py", "Implement gravity and collisions."),
            "RenderWorker": ("src/render.py", "Draw the world each frame."),
            "InputWorker": ("src/input.py", "Map keys to player actions."),
        },
        "reviewer": "EngineReviewer",
    },
    "DocsManager": {
        "charter": "Own the documentation and the how-to-play guide.",
        "doers": {
            "GuideWriter": ("docs/how-to-play.md", "Write the player guide."),
        },
        "reviewer": "DocsReviewer",
    },
}
ALL_DOERS = {
    name: spec for d in DEPARTMENTS.values() for name, spec in d["doers"].items()
}


def _who(messages: list[dict[str, Any]]) -> str:
    system = str(messages[0].get("content", "")) if messages else ""
    if "You are an Archivist" in system:
        return "archivist"
    if "sarcastic narrator" in system:
        return "narrator"
    if "CEO of TaskGenie" in system:
        return "CEO"
    m = re.search(r"You are ([A-Za-z0-9_]+), a (manager|worker)", system)
    return m.group(1) if m else "unknown"


def _is_task(msg: dict[str, Any]) -> bool:
    if msg.get("role") != "user":
        return False
    text = str(msg.get("content", ""))
    return not text.startswith(
        ("[Message from the user", "[archived summary", "You did not call")
    )


def _since_task(
    messages: list[dict[str, Any]],
) -> tuple[int, str, list[dict[str, Any]]]:
    """(assistant turns since the latest task, that task's text, messages after it)."""
    idx = max((i for i, m in enumerate(messages) if _is_task(m)), default=0)
    after = messages[idx + 1 :]
    turns = sum(1 for m in after if m.get("role") == "assistant")
    return turns, str(messages[idx].get("content", "")), after


def _results(after: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for m in after:
        if m.get("role") == "tool":
            try:
                value = json.loads(m.get("content") or "")
            except ValueError:
                continue
            if isinstance(value, dict):
                out.append(value)
    return out


def _user_note(messages: list[dict[str, Any]]) -> str:
    last = messages[-1] if messages else {}
    text = str(last.get("content", ""))
    if last.get("role") == "user" and text.startswith("[Message from the user"):
        return text.split("]:", 1)[-1].strip()
    return ""


def _call(tool: str, /, **args: Any) -> dict[str, Any]:
    return {"name": tool, "arguments": json.dumps(args)}


def _plan(who: str, messages: list[dict[str, Any]], ask: bool) -> dict[str, Any]:
    """Next reply for `who`: {reasoning, content, calls}."""
    turns, task, after = _since_task(messages)
    results = _results(after)
    handles = [r["task_handle"] for r in results if "task_handle" in r]
    hired = {
        r["name"]: r["agent_id"] for r in results if "agent_id" in r and "name" in r
    }
    note = _user_note(messages)
    prefix = f'Noted your message ("{note[:80]}"). ' if note else ""

    if who == "CEO":
        followup = task.startswith("USER FOLLOW-UP")
        answered = any(
            str(m.get("content", "")).startswith("USER ANSWER")
            for m in messages
            if m.get("role") == "user"
        )
        if ask and not answered and not followup and turns == 0:
            return {
                "reasoning": "The task is ambiguous about scope; worth one question before hiring.",
                "content": "Before I staff this up, one question about scope.",
                "calls": [
                    _call(
                        "ask_user",
                        question="Should the game target desktop or the browser?",
                        options=[
                            "Desktop (Python + pygame)",
                            "Browser (JavaScript + canvas)",
                        ],
                        context="It changes which departments I hire.",
                    )
                ],
            }
        if followup:
            engine = next(
                (
                    r["agent_id"]
                    for m in messages
                    if m.get("role") == "tool"
                    for r in [_safe_json(m.get("content"))]
                    if r.get("name") == "EngineManager"
                ),
                None,
            )
            if turns == 0 and engine:
                return {
                    "content": prefix
                    + "Follow-up received. Sending it to Engine, who owns the code.",
                    "calls": [
                        _call(
                            "assign",
                            agent_id=engine,
                            task=task.replace("USER FOLLOW-UP: ", ""),
                        )
                    ],
                }
            if turns == 1 and handles:
                return {
                    "content": "Waiting for Engine.",
                    "calls": [_call("await_results", task_handles=handles)],
                }
            return {
                "content": "Engine finished the follow-up.",
                "calls": [_call("complete", report=_report(followup=True))],
            }
        if turns == 0 or (ask and turns == 0):
            return {
                "reasoning": "Two independent facets: the engine and the docs. Two departments, in parallel.",
                "content": prefix
                + "This splits cleanly into engine work and documentation. "
                "I'll hire a manager for each and run them in parallel.",
                "calls": [
                    _call("hire", name=n, role_type="manager", role_prompt=d["charter"])
                    for n, d in DEPARTMENTS.items()
                ],
            }
        if turns == 1:
            return {
                "content": prefix
                + "Both departments are staffed. Assigning their work now.",
                "calls": [
                    _call(
                        "assign",
                        agent_id=hired[n],
                        task=f"{d['charter']} Deliver into the workspace.",
                    )
                    for n, d in DEPARTMENTS.items()
                    if n in hired
                ],
            }
        if turns == 2:
            return {
                "content": "Waiting on both departments.",
                "calls": [_call("await_results", task_handles=handles)],
            }
        if turns == 3:
            return {
                "content": "Both reported back. Let me check the workspace myself.",
                "calls": [_call("list_workspace")],
            }
        return {
            "reasoning": "Everything is in place and reviewed. Time to write it up.",
            "content": prefix + "The files are there and both reviewers signed off.",
            "calls": [_call("complete", report=_report())],
        }

    if who in DEPARTMENTS:
        dept = DEPARTMENTS[who]
        doers = list(dept["doers"])
        reviewer = dept["reviewer"]
        if task.startswith("Apply") or "follow" in task.lower():
            doers = doers[:1]
        if turns == 0:
            calls = [
                _call(
                    "hire", name=n, role_type="worker", role_prompt=dept["doers"][n][1]
                )
                for n in doers
                if n not in _known(messages)
            ]
            if reviewer not in _known(messages):
                calls.append(
                    _call(
                        "hire",
                        name=reviewer,
                        role_type="worker",
                        role_prompt="Review the department's files and ACCEPT or list fixes.",
                    )
                )
            if not calls:
                calls = [_call("list_workspace")]
            return {
                "reasoning": f"{len(doers)} doers and a reviewer; the doers can run in parallel.",
                "content": prefix
                + f"Staffing {who.replace('Manager', '')}: {', '.join(doers)}, reviewed by {reviewer}.",
                "calls": calls,
            }
        known = _known(messages)
        if turns == 1:
            return {
                "content": prefix + "Assigning the doers in parallel.",
                "calls": [
                    _call(
                        "assign",
                        agent_id=known[n],
                        task=f"{dept['doers'][n][1]} Write {dept['doers'][n][0]}.",
                    )
                    for n in doers
                ],
            }
        if turns == 2:
            return {
                "content": "Waiting for the doers.",
                "calls": [_call("await_results", task_handles=handles)],
            }
        if turns == 3:
            return {
                "content": "Doers are done. Handing over to the reviewer.",
                "calls": [
                    _call(
                        "assign",
                        agent_id=known[reviewer],
                        task="Review: " + ", ".join(dept["doers"][n][0] for n in doers),
                    )
                ],
            }
        if turns == 4:
            return {
                "content": "Waiting for the review.",
                "calls": [_call("await_results", task_handles=handles)],
            }
        if turns == 5 and handles:
            return {
                "content": prefix + "The reviewer accepted. Recording the review.",
                "calls": [
                    _call(
                        "review",
                        task_handle=handles[-1],
                        accepted=True,
                        feedback="Reviewer accepted every file on the first pass.",
                    )
                ],
            }
        return {
            "content": prefix + "Reviewer accepted. Reporting up.",
            "calls": [
                _call(
                    "complete",
                    report=f"{who}: delivered "
                    + ", ".join(dept["doers"][n][0] for n in doers)
                    + "; reviewer ACCEPTED.",
                )
            ],
        }

    if who in ALL_DOERS:
        path, job = ALL_DOERS[who]
        if turns == 0:
            return {
                "reasoning": f"I need to {job[0].lower() + job[1:]} Keep it small and runnable.",
                "content": prefix + f"Writing {path}.",
                "calls": [
                    _call(
                        "write_workspace",
                        path=path,
                        content=_file_body(who, path),
                        mode="overwrite",
                    )
                ],
            }
        calls = [_call("complete", report=f"Wrote {path} ({job})")]
        if who == "GuideWriter":
            calls.insert(
                0,
                _call(
                    "suggest_follow_up",
                    what_is_needed="Add screenshots to the how-to-play guide",
                    rationale="New players learn the controls faster with pictures.",
                    who_should_do_it="a worker with access to the running game",
                ),
            )
        return {"content": prefix + f"{path} is written.", "calls": calls}

    if who.endswith("Reviewer"):
        if turns == 0:
            return {
                "reasoning": "Check what exists before judging.",
                "content": prefix + "Looking at the files.",
                "calls": [_call("list_workspace")],
            }
        return {
            "content": prefix + "Everything requested is present and readable.",
            "calls": [
                _call(
                    "complete", report="ACCEPT: files present, structure is sensible."
                )
            ],
        }

    return {"content": "Done.", "calls": [_call("complete", report="Done.")]}


def _safe_json(text: Any) -> dict[str, Any]:
    try:
        value = json.loads(text or "")
    except (ValueError, TypeError):
        return {}
    return value if isinstance(value, dict) else {}


def _known(messages: list[dict[str, Any]]) -> dict[str, str]:
    out = {}
    for m in messages:
        if m.get("role") == "tool":
            r = _safe_json(m.get("content"))
            if "agent_id" in r and "name" in r and "role_type" in r:
                out[r["name"]] = r["agent_id"]
    return out


def _file_body(who: str, path: str) -> str:
    if path.endswith(".md"):
        return "# How to play\n\nArrow keys move. Space jumps. Avoid the ball pits.\n"
    return f'"""{path} -- written by {who}."""\n\n\ndef update(state, dt):\n    return state\n'


def _report(followup: bool = False) -> str:
    if followup:
        return "## Follow-up done\n\nEngine applied the change; the files are updated in the workspace."
    return (
        "## Summary\n\nA small physics game, built by two departments in parallel.\n\n"
        "| Department | Delivered |\n|---|---|\n"
        "| Engine | `src/physics.py`, `src/render.py`, `src/input.py` |\n"
        "| Docs | `docs/how-to-play.md` |\n\n"
        "Run it with `python -m src`.\n\n"
        "## Process retrospective\n\nBoth reviewers accepted on the first pass."
    )


# -- HTTP ---------------------------------------------------------------------


def _chunk(delta: dict[str, Any], finish: str | None = None) -> bytes:
    body = {
        "id": "chatcmpl-demo",
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": "demo",
        "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
    }
    return f"data: {json.dumps(body)}\n\n".encode()


def _pieces(text: str, size: int = 4) -> list[str]:
    return [text[i : i + size] for i in range(0, len(text), size)] or [""]


def make_app(speed: float, ask: bool, usage: bool) -> web.Application:
    delay = 0.0 if speed <= 0 else 0.025 / speed

    async def models(request: web.Request) -> web.Response:
        return web.json_response(
            {"object": "list", "data": [{"id": "demo", "object": "model"}]}
        )

    async def completions(request: web.Request) -> web.StreamResponse:
        req = await request.json()
        if req.get("stream_options") and not usage:
            return web.json_response(
                {"error": {"message": "Unrecognized request argument: stream_options"}},
                status=400,
            )
        messages = req.get("messages", [])
        who = _who(messages)
        if who == "archivist":
            plan = {
                "content": "Earlier: the agent planned, hired and assigned work; files were written.",
                "calls": [],
            }
        elif who == "narrator":
            plan = {
                "content": "Middle management, now with a web dashboard. Progress, allegedly.",
                "calls": [],
            }
        else:
            plan = _plan(who, messages, ask)
        prompt_tokens = sum(len(str(m.get("content", ""))) for m in messages) // 4
        calls = [
            dict(c, id=f"call_{uuid.uuid4().hex[:12]}") for c in plan.get("calls", [])
        ]
        out_chars = len(plan.get("content", "")) + sum(
            len(c["arguments"]) for c in calls
        )
        usage_body = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": out_chars // 4,
            "total_tokens": prompt_tokens + out_chars // 4,
        }

        if not req.get("stream"):
            message: dict[str, Any] = {
                "role": "assistant",
                "content": plan.get("content", ""),
            }
            if plan.get("reasoning"):
                message["reasoning_content"] = plan["reasoning"]
            if calls:
                message["tool_calls"] = [
                    {
                        "id": c["id"],
                        "type": "function",
                        "function": {"name": c["name"], "arguments": c["arguments"]},
                    }
                    for c in calls
                ]
            await asyncio.sleep(delay * 10)
            return web.json_response(
                {
                    "id": "chatcmpl-demo",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": "demo",
                    "choices": [
                        {
                            "index": 0,
                            "message": message,
                            "finish_reason": "tool_calls" if calls else "stop",
                        }
                    ],
                    "usage": usage_body,
                }
            )

        resp = web.StreamResponse(
            headers={"Content-Type": "text/event-stream", "Cache-Control": "no-cache"}
        )
        await resp.prepare(request)
        await resp.write(_chunk({"role": "assistant", "content": ""}))
        for piece in (
            _pieces(plan.get("reasoning", "")) if plan.get("reasoning") else []
        ):
            await resp.write(_chunk({"reasoning_content": piece}))
            await asyncio.sleep(delay)
        for piece in _pieces(plan.get("content", "")):
            await resp.write(_chunk({"content": piece}))
            await asyncio.sleep(delay)
        for i, c in enumerate(calls):
            await resp.write(
                _chunk(
                    {
                        "tool_calls": [
                            {
                                "index": i,
                                "id": c["id"],
                                "type": "function",
                                "function": {"name": c["name"], "arguments": ""},
                            }
                        ]
                    }
                )
            )
            for piece in _pieces(c["arguments"], 12):
                await resp.write(
                    _chunk(
                        {"tool_calls": [{"index": i, "function": {"arguments": piece}}]}
                    )
                )
                await asyncio.sleep(delay / 2)
        await resp.write(_chunk({}, "tool_calls" if calls else "stop"))
        if req.get("stream_options", {}).get("include_usage"):
            body = {
                "id": "chatcmpl-demo",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": "demo",
                "choices": [],
                "usage": usage_body,
            }
            await resp.write(f"data: {json.dumps(body)}\n\n".encode())
        await resp.write(b"data: [DONE]\n\n")
        await resp.write_eof()
        return resp

    app = web.Application()
    app.router.add_get("/v1/models", models)
    app.router.add_post("/v1/chat/completions", completions)
    return app


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=9123)
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--ask", action="store_true")
    parser.add_argument("--no-usage", action="store_true")
    args = parser.parse_args()
    web.run_app(
        make_app(args.speed, args.ask, not args.no_usage),
        host=args.host,
        port=args.port,
        print=lambda *_: print(
            f"demo model at http://{args.host}:{args.port}/v1", flush=True
        ),
    )


if __name__ == "__main__":
    main()
