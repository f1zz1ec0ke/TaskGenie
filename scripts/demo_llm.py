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
  --speed F      playback speed multiplier (default 1.0; 0 = no delays)
  --ask          the CEO asks you a question before starting
  --no-usage     reject `stream_options` like some servers do (tests fallback)
  --company N    a generated company of about N agents instead of the small
                 one (departments, teams, workers): a scale rehearsal
  --chaos P      each reply goes wrong with probability P (bad tool JSON, an
                 unknown tool, a call written as text, an empty reply, a slow
                 or dropped stream, HTTP 500, context overflow); best with
                 --company, whose agents retry what failed
  --seed S       make --chaos reproducible
  --slots K      behave like a server with K parallel slots: requests beyond
                 that queue here (and are counted -- TaskGenie should never
                 send more than its TASKGENIE_MAX_CONCURRENT_LLM)

When TaskGenie asks an agent to summarise itself ("[Context compaction]"),
the demo answers with a summary that carries what its scripts need, so the
agent picks up where it was.

GET /demo/stats reports requests by role, faults injected, peak concurrency
and how many requests had to queue at the server.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import re
import time
import uuid
from collections import Counter
from typing import Any

from aiohttp import web

DEPARTMENTS = {
    "EngineManager": {
        "delivers": "The game engine",
        "charter": "Own the game engine: physics, rendering and input.",
        "doers": {
            "PhysicsWorker": ("src/physics.py", "Implement gravity and collisions."),
            "RenderWorker": ("src/render.py", "Draw the world each frame."),
            "InputWorker": ("src/input.py", "Map keys to player actions."),
        },
        "reviewer": "EngineReviewer",
    },
    "DocsManager": {
        "delivers": "Player documentation",
        "charter": "Own the documentation and the how-to-play guide.",
        "doers": {
            "GuideWriter": ("docs/how-to-play.md", "Write the player guide."),
        },
        "reviewer": "DocsReviewer",
    },
}
# What each doer's work is on its manager's list of deliverables.
PARTS = {
    "PhysicsWorker": "Gravity and collisions",
    "RenderWorker": "Drawing the world",
    "InputWorker": "Controls",
    "GuideWriter": "How-to-play guide",
}
ALL_DOERS = {
    name: spec for d in DEPARTMENTS.values() for name, spec in d["doers"].items()
}


def _who(messages: list[dict[str, Any]]) -> str:
    system = str(messages[0].get("content", "")) if messages else ""
    if "You are an Archivist" in system:
        return "archivist"
    if "a team of AI agents working on a task" in system:
        return "narrator"
    if "CEO of TaskGenie" in system:
        return "CEO"
    m = re.search(r"You are ([A-Za-z0-9_]+), a (manager|worker)", system)
    return m.group(1) if m else "unknown"


def _titled(messages: list[dict[str, Any]], call: dict[str, Any]) -> dict[str, Any]:
    """`call` with the CEO's `name_session` before it, on its first turn."""
    task = next((str(m.get("content")) for m in messages if m["role"] == "user"), "")
    first = not any(m["role"] == "assistant" for m in messages)
    if first and call.get("calls"):
        words = task.split()
        while words and words[0].lower() in {"build", "make", "ship", "a", "an", "the"}:
            words.pop(0)
        name = " ".join(words[:5])
        call["calls"].insert(
            0, _call("name_session", name=name[:1].upper() + name[1:] or "Demo")
        )
    return call


# What TaskGenie says itself, in `user` messages of its own.
_NOT_A_TASK = (
    "[archived summary",
    "You did not call",
    "Your last replies had neither text nor a tool call",
    "Continue. (The session was paused",
)


# A message it was stopped before answering comes in one with its next task,
# closed by TaskGenie with a note that ends so.
_NEVER_ANSWERED = "Don't answer it now. What follows is new.]"


def _open_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """`messages`, without mail that needs no answer any more."""
    return [
        dict(m, content=m["content"].rpartition(_NEVER_ANSWERED)[2].strip())
        if m.get("role") == "user" and _NEVER_ANSWERED in str(m.get("content"))
        else m
        for m in messages
    ]


def _is_task(msg: dict[str, Any]) -> bool:
    if msg.get("role") != "user":
        return False
    text = str(msg.get("content", ""))
    if text.startswith(("[Message from", "[Reply from")):
        # Mail -- unless it's what woke an idle agent to answer it.
        return "is waiting for your answer" in text
    return not text.startswith(_NOT_A_TASK)


def _since_task(
    messages: list[dict[str, Any]],
) -> tuple[int, str, list[dict[str, Any]]]:
    """(assistant turns since the latest task, that task's text, messages after it)."""
    idx = max((i for i, m in enumerate(messages) if _is_task(m)), default=0)
    after = _recall(messages[idx + 1 :])
    turns = sum(1 for m in after if m.get("role") == "assistant")
    return turns, str(messages[idx].get("content", "")), after


# The scripts above read their progress off the history. A compaction
# replaces most of it with a summary the agent writes -- so the demo's
# summary carries what the scripts need (each tool call's name, id and a
# trimmed result), and `_recall` turns it back into tool turns. A real
# model reads its summary instead.
_MEMORY = "[demo-memory] "
_MEMORY_KEYS = ("agent_id", "name", "role_type", "task_handle", "status", "error")


def _remember(after: list[dict[str, Any]]) -> str:
    names: dict[str, str] = {}
    calls: list[list[str]] = []
    for m in after:
        if m.get("role") == "assistant":
            for tc in m.get("tool_calls") or []:
                names[tc.get("id", "")] = (tc.get("function") or {}).get("name", "")
        elif m.get("role") == "tool":
            cid = str(m.get("tool_call_id", ""))
            value = _safe_json(m.get("content"))
            # Only what the scripts read: who was hired, which handle went
            # to whom, how each result came back.
            kept: dict[str, Any] = {k: value[k] for k in _MEMORY_KEYS if k in value}
            for k, v in value.items():
                if isinstance(v, dict) and "status" in v:
                    kept[k] = {"status": v["status"]}
            content = json.dumps(kept) if value else str(m.get("content", ""))[:60]
            calls.append([cid, names.get(cid, ""), content])
    return _MEMORY + json.dumps(calls)


def _recall(after: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i, m in enumerate(after):
        text = str(m.get("content", "")) if m.get("role") == "user" else ""
        if not (text.startswith("[archived summary") and _MEMORY in text):
            out.append(m)
            continue
        raw = text.split(_MEMORY, 1)[1].split("\n", 1)[0]
        try:
            calls = json.loads(raw)
        except ValueError:
            continue
        later = {
            x.get("tool_call_id") for x in after[i + 1 :] if x.get("role") == "tool"
        }
        for cid, name, content in calls:
            if cid in later:
                continue  # kept verbatim after the summary
            out.append(
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": cid, "function": {"name": name, "arguments": "{}"}}
                    ],
                }
            )
            out.append({"role": "tool", "tool_call_id": cid, "content": content})
    return out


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
    step = _mail_step(
        who, messages, worker=who in ALL_DOERS or who.endswith("Reviewer")
    )
    if step is not None:
        return step
    _turns, task, after = _since_task(messages)
    turns = _script_turns(after)
    if who == "CEO" and (chat := _chat_followup(task)) is not None:
        return chat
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
                            deliverables=[DEPARTMENTS["EngineManager"]["delivers"]],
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
                "calls": [
                    *_accept(handles),
                    _call("complete", report=_report(followup=True)),
                ],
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
                ]
                + [
                    _call(
                        "deliverables",
                        add=[d["delivers"] for d in DEPARTMENTS.values()],
                    )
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
                        deliverables=[d["delivers"]],
                    )
                    for n, d in DEPARTMENTS.items()
                    if n in hired
                ],
            }
        if turns >= 2:
            # An assignment refused because the manager was answering a
            # message (the user asked how it's going just then): a real
            # model reads the refusal and tries again; so does this one.
            assigned = {r.get("agent_id") for r in results if "task_handle" in r}
            missing = [
                n for n in DEPARTMENTS if n in hired and hired[n] not in assigned
            ]
            if missing:
                return {
                    "content": f"{_RETRY}: they were busy answering a message.",
                    "calls": [_call("wait_for_messages", seconds=1)]
                    + [
                        _call(
                            "assign",
                            agent_id=hired[n],
                            task=f"{DEPARTMENTS[n]['charter']} Deliver into the workspace.",
                            deliverables=[DEPARTMENTS[n]["delivers"]],
                        )
                        for n in missing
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
                "calls": [_call("list_workspace"), *_accept(handles)],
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
            if calls:
                calls.append(_call("deliverables", add=[PARTS[n] for n in doers]))
            else:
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
                        deliverables=[PARTS[n]],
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
                "calls": _accept(handles),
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
    for m in _recall(messages):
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


# -- messages (the chat with the CEO, agent-to-agent mail) ---------------------------
#
# Mail arrives as a `user` message starting "[Message from ..." / "[Reply
# from ...". The CEO answers the user (check_status, ask a manager, reply);
# managers and workers answer whoever wrote. These turns don't advance the
# scripts above, and neither does an `await_results` a message cut short.

_MAIL_PREFIXES = ("[Message from", "[Reply from")
# Opens TaskGenie's request for an agent to summarise its own context.
_SELF_COMPACTION = "[Context compaction]"
_MAIL_TOOLS = {"check_status", "message", "reply_to_user", "wait_for_messages"}
# How the CEO's turn opens when it sends a refused assignment again.
_RETRY = "Assigning again"


def _mail_part(text: str) -> str | None:
    """The mail in a user message: all of it, or -- mail that arrived as a
    turn began is sent merged after the turn's task -- the part after it."""
    if text.startswith(_MAIL_PREFIXES):
        return text
    starts = [i for p in _MAIL_PREFIXES if (i := text.find("\n\n" + p)) >= 0]
    return text[min(starts) + 2 :] if starts else None


def _is_mail(msg: dict[str, Any]) -> bool:
    return (
        msg.get("role") == "user"
        and _mail_part(str(msg.get("content", ""))) is not None
    )


def _tool_names(msg: dict[str, Any]) -> list[str]:
    return [
        (tc.get("function") or {}).get("name", "") for tc in msg.get("tool_calls") or []
    ]


def _partial(value: Any) -> bool:
    return isinstance(value, dict) and any(
        isinstance(v, dict) and v.get("status") == "still_running"
        for v in value.values()
    )


def _script_turns(after: list[dict[str, Any]]) -> int:
    """Assistant turns that moved the script on: not ones spent on mail,
    nor an await_results a message cut short."""
    replies = {
        m.get("tool_call_id"): _safe_json(m.get("content"))
        for m in after
        if m.get("role") == "tool"
    }
    count = 0
    for m in after:
        if m.get("role") != "assistant":
            continue
        calls = m.get("tool_calls") or []
        names = {(tc.get("function") or {}).get("name", "") for tc in calls}
        if names and names <= _MAIL_TOOLS:
            continue
        if str(m.get("content") or "").startswith(_RETRY):
            continue  # an assignment refused earlier, sent again
        if "await_results" in names and any(
            (tc.get("function") or {}).get("name") == "await_results"
            and _partial(replies.get(tc.get("id")))
            for tc in calls
        ):
            continue
        count += 1
    return count


def _open_handles(after: list[dict[str, Any]]) -> list[str]:
    assigned = [r["task_handle"] for r in _results(after) if "task_handle" in r]
    finished = {
        h
        for r in _results(after)
        for h, v in r.items()
        if isinstance(v, dict)
        and v.get("status") not in (None, "still_running", "woken")
    }
    return [h for h in assigned if h not in finished]


def _reawait(handles: list[str]) -> list[dict[str, Any]]:
    return [_call("await_results", task_handles=handles)] if handles else []


def _mail_step(
    who: str, messages: list[dict[str, Any]], worker: bool
) -> dict[str, Any] | None:
    """A reply if `who` has mail to deal with, else None."""
    _turns, task, after = _since_task(messages)
    open_handles = _open_handles(after)
    if task.startswith(_MAIL_PREFIXES):
        # Woken between assignments to answer: answer (again, if that call
        # went wrong), done.
        state = "my file is written" if worker else "my team's work is delivered"
        return {
            "content": "Answering.",
            "calls": [_call("complete", report=f"All good: {state}; nothing pending.")],
        }
    last = messages[-1] if messages else {}
    text = str(last.get("content", ""))
    if _is_mail(last):
        text = _mail_part(text) or text
        body = text.split("]:", 1)[-1].strip()
        if who == "CEO":
            if "[Message from the user" in text:
                managers = [aid for name, aid in _known(messages).items()]
                if body.rstrip().endswith("?"):
                    calls = [_call("check_status")]
                    if managers:
                        calls.append(
                            _call(
                                "message",
                                to=managers[0],
                                text="The user is asking how it's going. Where are you at?",
                            )
                        )
                    return {
                        "reasoning": "The user wants an update: check the team, ask a manager.",
                        "content": "Let me check on the team.",
                        "calls": calls,
                    }
                return {
                    "content": "Noted.",
                    "calls": [
                        _call(
                            "reply_to_user",
                            text=f'Got it: "{body[:80]}". I\'ll pass it on to the team.',
                        ),
                        *_reawait(open_handles),
                    ],
                }
            sender = re.match(r"\[(?:Reply|Message) from ([^,(\]]+)", text)
            name = sender.group(1).strip() if sender else "A manager"
            return {
                "content": "Passing that on.",
                "calls": [
                    _call("reply_to_user", text=f"{name} says: {body[:300]}"),
                    *_reawait(open_handles),
                ],
            }
        sender_id = re.search(r"\(id ([^)]+)\)\]", text)
        to = sender_id.group(1) if sender_id else "manager"
        if worker:
            answer = "On it, my file is nearly done."
        else:
            assigned = [r for r in _results(after) if "task_handle" in r]
            done = len(assigned) - len(open_handles)
            answer = f"{done} of {len(assigned)} done, the rest are working."
        return {
            "content": "Answering.",
            "calls": [_call("message", to=to, text=answer), *_reawait(open_handles)],
        }
    prev = next((m for m in reversed(messages) if m.get("role") == "assistant"), None)
    if (
        who == "CEO"
        and prev is not None
        and "check_status" in _tool_names(prev)
        and last.get("role") == "tool"
    ):
        status = next(
            (
                str(m.get("content"))
                for m in reversed(messages)
                if m.get("role") == "tool"
                and str(m.get("content", "")).startswith("Status at")
            ),
            "",
        )
        summary = (
            status.splitlines()[0].split("--", 1)[-1].strip() if status else "busy"
        )
        return {
            "content": "Here's where we are.",
            "calls": [
                _call(
                    "reply_to_user",
                    text=f"Quick update: {summary} I've asked a manager for detail and will pass it on.",
                ),
                *_reawait(open_handles),
            ],
        }
    return None


def _chat_followup(task: str) -> dict[str, Any] | None:
    """A follow-up that's just a question: answer it and stand by."""
    if not task.startswith("USER FOLLOW-UP"):
        return None
    question = task.split("\n", 1)[0].replace("USER FOLLOW-UP: ", "")
    if not question.rstrip().endswith("?"):
        return None
    return {
        "content": "That's a question, not new work.",
        "calls": [
            _call(
                "reply_to_user",
                text="Everything is delivered and reviewed; the report and files are up to date.",
            ),
            _call("stand_by", note="answered a question"),
        ],
    }


# -- a big company (--company N) ---------------------------------------------------
#
# The CEO hires departments; in a big company each department hires teams;
# the leaves are workers who each write one file. Every agent decides its next
# step from what has actually succeeded so far (hired, assigned, awaited,
# written) rather than from a turn count, so a reply that went wrong
# (--chaos) is simply retried on the next turn.

_ERROR_PREFIXES = (
    "ERROR",
    "[error]",
    "[tool_error]",
    "[tool_pipeline_error]",
    "[tool_args_error]",
    "[unknown_tool]",
)


def _accept(handles: list[str]) -> list[dict[str, Any]]:
    return [
        _call("review", task_handle=h, accepted=True, feedback="Accepted.")
        for h in handles
    ]


class Company:
    """Shape of a generated org of about `size` agents."""

    def __init__(self, size: int) -> None:
        size = max(4, size)
        if size <= 40:
            self.depts = max(1, round((size - 1) ** 0.5))
            self.teams = 0
            self.workers = max(1, (size - 1 - self.depts) // self.depts)
        else:
            self.depts = max(2, round(size ** (1 / 3)))
            self.teams = self.depts
            leaves = size - 1 - self.depts - self.depts * self.teams
            self.workers = max(1, round(leaves / (self.depts * self.teams)))

    @property
    def total(self) -> int:
        managers = self.depts * (1 + self.teams)
        leaves = self.depts * max(1, self.teams) * self.workers
        return 1 + managers + leaves

    def children(self, who: str) -> list[str]:
        if who == "CEO":
            return [f"Dept{i}" for i in range(1, self.depts + 1)]
        m = re.fullmatch(r"Dept(\d+)", who)
        if m and self.teams:
            return [f"{who}Team{j}" for j in range(1, self.teams + 1)]
        if m or re.fullmatch(r"Dept\d+Team\d+", who):
            return [f"{who}W{k}" for k in range(1, self.workers + 1)]
        return []

    def is_worker(self, who: str) -> bool:
        return bool(re.fullmatch(r"Dept\d+(Team\d+)?W\d+", who))


def _outcomes(after: list[dict[str, Any]]) -> list[tuple[str, Any, bool]]:
    """(tool, parsed result, succeeded) for each tool reply in `after`."""
    names: dict[str, str] = {}
    out: list[tuple[str, Any, bool]] = []
    for m in after:
        if m.get("role") == "assistant":
            for tc in m.get("tool_calls") or []:
                names[tc.get("id", "")] = (tc.get("function") or {}).get("name", "")
        elif m.get("role") == "tool":
            content = str(m.get("content") or "")
            ok = not content.lstrip().startswith(_ERROR_PREFIXES)
            value = _safe_json(content)
            if "error" in value:
                ok = False
            out.append((names.get(m.get("tool_call_id", ""), ""), value, ok))
    return out


def _company_plan(
    who: str, messages: list[dict[str, Any]], company: Company
) -> dict[str, Any]:
    step = _mail_step(who, messages, worker=company.is_worker(who))
    if step is not None:
        return step
    _turns, task, after = _since_task(messages)
    task = task.removesuffix(_mail_part(task) or "").strip()  # (not mail with it)
    if who == "CEO" and (chat := _chat_followup(task)) is not None:
        return chat
    outcomes = _outcomes(after)
    note = _user_note(messages)
    prefix = f'Noted your message ("{note[:80]}"). ' if note else ""

    if company.is_worker(who):
        wrote = any(tool == "write_workspace" and ok for tool, _v, ok in outcomes)
        path = (
            re.sub(r"(Dept\d+)(Team\d+)?(W\d+)", r"\1/\2/\3", who)
            .lower()
            .replace("//", "/")
        )
        if "you haven't seen this version" in str(messages[-1].get("content")):
            # Its own from before a restart, say: looked at first, as told.
            return {
                "content": f"Reading {path}.md first.",
                "calls": [_call("read_workspace", path=f"{path}.md")],
            }
        if not wrote:
            return {
                "reasoning": f"My part: {task[:80]}. One file, kept small.",
                "content": prefix + f"Writing {path}.md.",
                "calls": [
                    _call(
                        "write_workspace",
                        path=f"{path}.md",
                        content=f"# {who}\n\nDone: {task[:120]}\n",
                        mode="overwrite",
                    )
                ],
            }
        return {
            "content": prefix + "Written.",
            "calls": [_call("complete", report=f"{who} wrote {path}.md")],
        }

    kids = company.children(who)
    known = _known(messages)
    missing = [k for k in kids if k not in known]
    # (Its list, once: also in what a compaction left of the history. Not
    # what it said itself, or was told in a message.)
    listed = any(
        re.search(r"\b\d+ of \d+ done|is that already", str(m.get("content") or ""))
        for m in messages
        if m.get("role") == "tool"
        or str(m.get("content") or "").startswith("[archived summary")
    )
    items = [] if listed else [_call("deliverables", add=[f"{k} part" for k in kids])]
    if items and not missing:
        return {"content": prefix + "Listing what's due.", "calls": items}
    if missing:
        role = "worker" if company.is_worker(missing[0]) else "manager"
        return {
            "reasoning": f"{len(kids)} reports under me; {len(missing)} still to hire.",
            "content": prefix + f"Hiring {len(missing)}.",
            "calls": items
            + [
                _call(
                    "hire",
                    name=k,
                    role_type=role,
                    role_prompt=f"Own the {k} slice of the work.",
                )
                for k in missing
            ],
        }
    handles = {
        v["agent_id"]: v["task_handle"]
        for tool, v, ok in outcomes
        if tool == "assign" and ok and "task_handle" in v
    }
    todo = [k for k in kids if known[k] not in handles]
    if todo:
        return {
            "content": prefix + f"Assigning {len(todo)} in parallel.",
            "calls": [
                _call(
                    "assign",
                    agent_id=known[k],
                    task=f"Deliver the {k} part of: {task[:100]}",
                    deliverables=[f"{k} part"],
                )
                for k in todo
            ],
        }
    if not any(
        tool == "await_results" and ok and not _partial(v) for tool, v, ok in outcomes
    ):
        return {
            "content": f"Waiting on {len(handles)}.",
            "calls": [_call("await_results", task_handles=list(handles.values()))],
        }
    judged = " ".join(
        str(m.get("content") or "") for m in after if m.get("role") == "tool"
    )
    unread = [h for h in handles.values() if f"ACCEPTED for {h}" not in judged]
    if unread:
        return {
            "content": prefix + f"Accepting {len(unread)}.",
            "calls": _accept(unread),
        }
    if who == "CEO":
        rows = "\n".join(f"| {k} | delivered |" for k in kids)
        report = (
            f"## Summary\n\nA company of {company.total} agents delivered the task.\n\n"
            f"| Department | Status |\n|---|---|\n{rows}\n"
        )
    else:
        report = f"{who}: all {len(kids)} reports delivered."
    return {
        "content": prefix + "Everyone reported back.",
        "calls": [_call("complete", report=report)],
    }


# -- faults (--chaos P) ---------------------------------------------------------------

FAULTS = (
    ("bad_json", 3),  # tool arguments that aren't JSON
    ("unknown_tool", 2),  # a tool that doesn't exist
    ("text_call", 3),  # the call written as text instead of a tool call
    ("empty", 2),  # nothing at all
    ("slow", 2),  # a very slow stream
    ("drop", 2),  # the connection drops mid-stream
    ("http500", 2),  # the server errors
    ("context", 1),  # "maximum context length exceeded"
)


def _pick_fault(rng: Any) -> str:
    total = sum(w for _f, w in FAULTS)
    r = rng.uniform(0, total)
    for fault, weight in FAULTS:
        r -= weight
        if r <= 0:
            return fault
    return FAULTS[-1][0]


def _apply_fault(plan: dict[str, Any], fault: str) -> dict[str, Any]:
    plan = dict(plan)
    calls = list(plan.get("calls", []))
    if fault == "bad_json" and calls:
        calls[0] = dict(calls[0], arguments=calls[0]["arguments"][:-1] + ',"oops":')
    elif fault == "unknown_tool" and calls:
        calls[0] = dict(calls[0], name="do_the_thing")
    elif fault == "text_call" and calls:
        first = calls[0]
        plan["content"] = (
            plan.get("content", "")
            + f'\n<tool_call>{{"name": "{first["name"]}", "arguments": {first["arguments"]}}}</tool_call>'
        )
        calls = []
    elif fault == "empty":
        plan = {"content": ""}
        calls = []
    plan["calls"] = calls
    return plan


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


def make_app(
    speed: float,
    ask: bool,
    usage: bool,
    *,
    company: int = 0,
    chaos: float = 0.0,
    seed: int | None = None,
    slots: int = 0,
) -> web.Application:
    delay = 0.0 if speed <= 0 else 0.025 / speed
    org = Company(company) if company else None
    rng = random.Random(seed)
    gate = asyncio.Semaphore(slots) if slots else None
    stats: dict[str, Any] = {
        "requests": 0,
        "by_role": Counter(),
        "faults": Counter(),
        "active": 0,
        "peak": 0,
        "queued_at_server": 0,
        "company_size": org.total if org else None,
        # Agents asked to summarise themselves, and the requests that
        # carried reasoning back in their history (see below).
        "compactions": 0,
        "reasoning_sent_back": 0,
        # Requests per conversation id (the `user` field TaskGenie sends).
        "by_conversation": Counter(),
    }
    held: dict[int, web.Request] = {}  # those that have a slot, by id()

    async def models(request: web.Request) -> web.Response:
        return web.json_response(
            {"object": "list", "data": [{"id": "demo", "object": "model"}]}
        )

    async def demo_stats(request: web.Request) -> web.Response:
        return web.json_response(
            {k: dict(v) if isinstance(v, Counter) else v for k, v in stats.items()}
        )

    def role_of(who: str) -> str:
        if who in ("archivist", "narrator", "CEO"):
            return who.lower()
        if org is not None:
            return "worker" if org.is_worker(who) else "manager"
        return "manager" if who in DEPARTMENTS else "worker"

    async def completions(request: web.Request) -> web.StreamResponse:
        req = await request.json()
        if req.get("stream_options") and not usage:
            return web.json_response(
                {"error": {"message": "Unrecognized request argument: stream_options"}},
                status=400,
            )
        stats["requests"] += 1
        stats["by_conversation"][str(req.get("user") or "(none)")] += 1
        if gate is not None:
            # (A slot whose client hung up is one it gave back: this server
            # notices at its next write.)
            if gate.locked() and all(
                r.transport is not None and not r.transport.is_closing()
                for r in held.values()
            ):
                stats["queued_at_server"] += 1
            await gate.acquire()
        held[id(request)] = request
        stats["active"] += 1
        stats["peak"] = max(stats["peak"], stats["active"])
        try:
            return await respond(request, req)
        finally:
            del held[id(request)]
            stats["active"] -= 1
            if gate is not None:
                gate.release()

    async def respond(request: web.Request, req: dict[str, Any]) -> web.StreamResponse:
        messages = _open_messages(req.get("messages", []))
        who = _who(messages)
        stats["by_role"][role_of(who)] += 1
        fault = _pick_fault(rng) if chaos and rng.random() < chaos else None
        if (
            fault
            and who in ("archivist", "narrator")
            and fault not in ("http500", "slow")
        ):
            fault = None
        if fault:
            stats["faults"][fault] += 1
        if fault == "http500":
            return web.json_response(
                {"error": {"message": "demo: injected server error"}}, status=500
            )
        if fault == "context":
            return web.json_response(
                {
                    "error": {
                        "message": "This model's maximum context length is 4096 tokens.",
                        "code": "context_length_exceeded",
                    }
                },
                status=400,
            )
        last = messages[-1] if messages else {}
        if any(m.get("reasoning_content") for m in messages):
            stats["reasoning_sent_back"] += 1
        if last.get("role") == "user" and _SELF_COMPACTION in str(last.get("content")):
            # An agent asked to summarise its own context (TaskGenie sends
            # its whole history plus this request).
            stats["compactions"] += 1
            _turns, _task, after = _since_task(messages[:-1])
            plan = {
                "reasoning": "What do I need to carry on? The task, what's done, what's open.",
                "content": (
                    f"I'm {who}; my work so far, step by step:\n" + _remember(after)
                ),
                "calls": [],
            }
        elif who == "archivist":
            plan = {
                "content": "Earlier: the agent planned, hired and assigned work; files were written.",
                "calls": [],
            }
        elif who == "narrator":
            plan = {
                "content": "Middle management, now with a web dashboard. Progress, allegedly.",
                "calls": [],
            }
        elif org is not None:
            plan = _company_plan(who, messages, org)
            plan = _titled(messages, plan) if who == "CEO" else plan
        else:
            plan = _plan(who, messages, ask)
            plan = _titled(messages, plan) if who == "CEO" else plan
        if fault in ("bad_json", "unknown_tool", "text_call", "empty"):
            plan = _apply_fault(plan, fault)
        step = delay * (15 if fault == "slow" else 1)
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
            await asyncio.sleep(step * 10)
            if fault == "drop" and request.transport is not None:
                request.transport.close()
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
            await asyncio.sleep(step)
        for n, piece in enumerate(_pieces(plan.get("content", ""))):
            if fault == "drop" and n == 3 and request.transport is not None:
                request.transport.close()  # mid-stream: the client must retry
                return resp
            await resp.write(_chunk({"content": piece}))
            await asyncio.sleep(step)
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
                await asyncio.sleep(step / 2)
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
    app.router.add_get("/demo/stats", demo_stats)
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
    parser.add_argument("--company", type=int, default=0)
    parser.add_argument("--chaos", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--slots", type=int, default=0)
    args = parser.parse_args()
    web.run_app(
        make_app(
            args.speed,
            args.ask,
            not args.no_usage,
            company=args.company,
            chaos=args.chaos,
            seed=args.seed,
            slots=args.slots,
        ),
        host=args.host,
        port=args.port,
        print=lambda *_: print(
            f"demo model at http://{args.host}:{args.port}/v1", flush=True
        ),
    )


if __name__ == "__main__":
    main()
