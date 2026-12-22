"""Schemas for tools used by managers and the CEO.

These are dispatched directly by Agent._execute_tool / Agent.run since they
mutate agent state and the run loop. We still register them so the registry
can track versions/hashes for resume-time diffs.
"""

from __future__ import annotations

from taskgenie.tools.registry import REGISTRY

_HIRE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "hire",
        "description": (
            "Hire a new subordinate by writing their role prompt. Returns the "
            "new agent_id you will use to assign tasks to them. Does NOT assign "
            "a task yet — call `assign` afterwards."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "A descriptive name for the subordinate (PascalCase, e.g. 'PricingResearcher').",
                },
                "role_type": {
                    "type": "string",
                    "enum": ["manager", "worker"],
                    "description": "Manager = can hire others. Worker = does the actual work with tools.",
                },
                "role_prompt": {
                    "type": "string",
                    "description": (
                        "The charter you are writing for this agent: their domain, what to deliver, "
                        "constraints, what tools they should use. Be specific and tailored to the task."
                    ),
                },
            },
            "required": ["name", "role_type", "role_prompt"],
        },
    },
}

_ASSIGN_SCHEMA = {
    "type": "function",
    "function": {
        "name": "assign",
        "description": (
            "Dispatch a task to a subordinate. Returns a task_handle immediately — "
            "the subordinate runs in the background. Call this multiple times before "
            "`await_results` to run subordinates IN PARALLEL."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "agent_id": {"type": "string", "description": "ID returned by `hire`."},
                "task": {
                    "type": "string",
                    "description": "The specific task you want this subordinate to complete.",
                },
                "deliverables": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "The items of your `deliverables` list this is for, by id "
                        "(['d2']). They show as in progress until you accept the "
                        "result with `review`. New work for a finished one reopens it."
                    ),
                },
            },
            "required": ["agent_id", "task"],
        },
    },
}

_AWAIT_RESULTS_SCHEMA = {
    "type": "function",
    "function": {
        "name": "await_results",
        "description": (
            "Wait until the given task handles complete, then return each subordinate's "
            "structured result: {status: 'done'|'blocked'|'error', ...}. Pass multiple "
            "handles to gather parallel work.\n"
            "Returns EARLY when a message arrives for you (from the user, your manager or "
            "someone in your team): handles that finished have their result, the rest "
            "come back as {status: 'still_running'} and the message is shown next. "
            "Answer it if it needs an answer, then call `await_results` again with the "
            "handles still running -- they keep going meanwhile. Don't `complete` while "
            "handles are still running: that cancels them.\n"
            "Also returns EARLY when everyone you're still waiting on is waiting for a "
            "message (`wait_for_messages`) -- their handles come back still_running "
            "with waiting_for_messages: true. They won't finish until someone writes: "
            "if you told them to hold for your go-ahead, `message` them now, then "
            "await again."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "task_handles": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Handles returned by `assign`.",
                }
            },
            "required": ["task_handles"],
        },
    },
}

_REVIEW_SCHEMA = {
    "type": "function",
    "function": {
        "name": "review",
        "description": (
            "Record your verdict on a finished task. The deliverables it was for are "
            "done once you accept it, and only then: a finished result you haven't "
            "reviewed shows as awaiting your review. Use `accepted=false` with feedback "
            "if you intend to re-assign, rehire, or fire (the feedback is for the "
            "record: tell them in the next `assign`)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "task_handle": {"type": "string"},
                "accepted": {"type": "boolean"},
                "feedback": {"type": "string"},
            },
            "required": ["task_handle", "accepted", "feedback"],
        },
    },
}

_REHIRE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "rehire",
        "description": (
            "Replace a subordinate's role prompt — same agent identity, new charter. "
            "Resets their message history, and stops work their own team is still on. "
            "Use this when they're capable but mis-scoped."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "agent_id": {"type": "string"},
                "new_role_prompt": {"type": "string"},
            },
            "required": ["agent_id", "new_role_prompt"],
        },
    },
}

_FIRE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "fire",
        "description": (
            "Terminate a subordinate. Cancels their pending tasks. Use when they "
            "are unrecoverable or no longer needed."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "agent_id": {"type": "string"},
                "reason": {"type": "string"},
            },
            "required": ["agent_id", "reason"],
        },
    },
}

_COMPLETE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "complete",
        "description": (
            "Return your final report to whoever assigned you the task. Ends your run, and "
            "any work you assigned that's still going on: `await_results` it first. "
            "Make the report self-contained — your parent will not see your internal narration."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "report": {
                    "type": "string",
                    "description": "The synthesized deliverable. Be thorough and well-structured.",
                },
                "task_finished": {
                    "type": "boolean",
                    "description": (
                        "Only when a message woke you while your task was unfinished: cut "
                        "off, or blocked (you're told so then). True if that task is "
                        "finished now, and this report is its report. Otherwise leave it out."
                    ),
                },
            },
            "required": ["report"],
        },
    },
}

_REPORT_BLOCKER_SCHEMA = {
    "type": "function",
    "function": {
        "name": "report_blocker",
        "description": (
            "Declare that you cannot complete your task and need help to proceed. Ends your run. "
            "The blocker bubbles up to whoever assigned you. Your parent will either resolve it "
            "(by re-scoping, rehiring, or hiring different subordinates) or escalate it further. "
            "If the CEO calls this, the user is prompted to provide whatever is needed and your "
            "work then resumes. Use this when you've genuinely exhausted your options — not for "
            "minor friction. Do NOT fabricate results to avoid reporting a blocker."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "reason": {
                    "type": "string",
                    "description": "What is blocking you? Be specific.",
                },
                "needs": {
                    "type": "string",
                    "description": "What specifically would unblock you?",
                },
                "partial_progress": {
                    "type": "string",
                    "description": "What you accomplished before getting stuck.",
                },
            },
            "required": ["reason", "needs"],
        },
    },
}

_ASK_USER_SCHEMA = {
    "type": "function",
    "function": {
        "name": "ask_user",
        "description": (
            "Pause your run and ask the user a question. Ends your run; the user is "
            "prompted, and once they answer your work resumes with their reply appended "
            "to your history. Use this when guessing wrong would invalidate significant "
            "downstream work — output format, audience, scope ambiguity, choice between "
            "two reasonable interpretations. Do NOT use for trivial decisions you can "
            "make yourself, or for things the user already specified in their original "
            "request. Cheaper to ask once now than rebuild 300 steps of work later. "
            "This is yours alone — when subordinates `report_blocker` you can decide "
            "whether to convert their blocker into an `ask_user` of your own."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "question": {
                    "type": "string",
                    "description": "The specific question to put to the user. Phrase it so they can answer in one sentence.",
                },
                "options": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional shortlist of suggested answers the user can pick from.",
                },
                "context": {
                    "type": "string",
                    "description": "Brief context: what you've decided so far, why you're asking, what's at stake. One paragraph max.",
                },
            },
            "required": ["question"],
        },
    },
}

_SUGGEST_FOLLOW_UP_SCHEMA = {
    "type": "function",
    "function": {
        "name": "suggest_follow_up",
        "description": (
            "Buffer a suggestion for additional work that should be done. Does NOT end your "
            "run — you keep working after calling this. When you eventually `complete`, your "
            "buffered suggestions ride along to your parent in the follow_ups field. The "
            "parent decides whether to spawn a new sibling, expand their own scope, or relay "
            "the suggestion further up the chain. Use this when you notice work that's "
            "ADJACENT to your assigned task but out of your direct scope — genuine gaps, "
            "not vague ideas."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "what_is_needed": {
                    "type": "string",
                    "description": "Specifically what additional work should be done.",
                },
                "rationale": {
                    "type": "string",
                    "description": "Why this matters — what gap or opportunity you noticed.",
                },
                "who_should_do_it": {
                    "type": "string",
                    "description": "Optional hint about who should pick this up (e.g. 'a sub-manager focused on X', 'a worker who can do Y').",
                },
            },
            "required": ["what_is_needed", "rationale"],
        },
    },
}


_DELIVERABLES_SCHEMA = {
    "type": "function",
    "function": {
        "name": "deliverables",
        "description": (
            "Your list of what you have to deliver. The user follows the work by it, "
            "and it's yours to keep when your history is summarised. One item for each "
            "thing you'd accept on its own: an outcome ('Track editor'), not a step or "
            "an agent. Name the item in `assign`, and its state follows the work: in "
            "progress, blocked, finished, and done once you accept the result with "
            "`review`. So don't report progress here; call this when the plan changes, "
            "which it may at any time: `add` items, `change` some (reword, drop, "
            "reopen a finished one). Without arguments it shows the list. The leads "
            "under you keep lists of their own, shown under the item they work on: "
            "don't copy their parts into yours.\n"
            "What it can't do, it says, and does the rest: (1) no such item: use the "
            "id it was given (d1, d2, ...). (2) Marking one done that's still being "
            "worked on: await the result and `review` it. (3) Dropping without a "
            "`reason`: give one, the user sees it. (4) Adding what's there already: "
            "`change` that one."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "add": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Titles of new items, a few words each.",
                },
                "change": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": {"type": "string", "description": "e.g. 'd2'."},
                            "to": {
                                "type": "string",
                                "enum": ["reopen", "drop", "done"],
                                "description": (
                                    "reopen: it's to be done (again). drop: it's no "
                                    "longer wanted. done: you accept it as it is, "
                                    "without a task to review."
                                ),
                            },
                            "title": {
                                "type": "string",
                                "description": "A new title, to reword it.",
                            },
                            "reason": {
                                "type": "string",
                                "description": "Why it's dropped.",
                            },
                        },
                        "required": ["id"],
                    },
                },
            },
            "required": [],
        },
    },
}

_CHECK_STATUS_SCHEMA = {
    "type": "function",
    "function": {
        "name": "check_status",
        "description": (
            "See how your team is doing right now, without interrupting anyone: for each "
            "member, its status and for how long, its current task, what it's waiting on "
            "(its team, or a model slot), its last tool and what it last said, unread "
            "messages and blockers -- plus a count by status. Instant and free (no one is "
            "asked; this reads the live state). Use it whenever you're asked how things are "
            "going, before messaging anyone. To get someone's own account, `message` them."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "agent_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Members to report on (anyone in your team). Default: your direct reports.",
                },
                "depth": {
                    "type": "integer",
                    "description": "Levels to show below each one (1 = just them, default 2, max 4).",
                },
            },
            "required": [],
        },
    },
}

_MESSAGE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "message",
        "description": (
            "Send a message to someone in your team (any level below you) or to your own "
            "manager: a question, a heads-up, a change of plan. Leads (managers) can also "
            "message any other lead in the company directly (`directory` lists them): "
            "don't route it through your manager. Doesn't end your turn.\n"
            "- If they're working, they read it at their next step; if they're waiting "
            "on their own team, it wakes them.\n"
            "- If they're idle (between assignments), they're woken to answer it, and "
            "their answer comes back to you as a message. (Not at the end of a long chain "
            "of messages that each answer another: the result says so.)\n"
            "Answers arrive as messages: `await_results` and `wait_for_messages` both "
            "wake for them. To give someone new WORK, use `assign` instead. To answer a "
            "message you received, `message` its sender back (its id is in the message)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "to": {
                    "type": "string",
                    "description": "Agent id (or 'manager' for your own manager).",
                },
                "text": {
                    "type": "string",
                    "description": "The message. Be specific about what you need back.",
                },
            },
            "required": ["to", "text"],
        },
    },
}

_WAIT_FOR_MESSAGES_SCHEMA = {
    "type": "function",
    "function": {
        "name": "wait_for_messages",
        "description": (
            "Wait until a message arrives for you (e.g. the answer to one you sent), or "
            "until `seconds` pass. Returns at once if one is already waiting. The messages "
            "are shown next. Managers waiting on their team's work should use "
            "`await_results`, which also wakes for messages."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "seconds": {
                    "type": "integer",
                    "description": "Most seconds to wait (default 120, max 900).",
                },
            },
            "required": [],
        },
    },
}

_REPLY_TO_USER_SCHEMA = {
    "type": "function",
    "function": {
        "name": "reply_to_user",
        "description": (
            "Say something to the user in your conversation with them: answer their "
            "question, give a progress update, confirm a change of plan. Doesn't end your "
            "turn or wait for an answer (use `ask_user` when you need one). Plain prose, "
            "a few sentences; the user is reading on a phone as often as not."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "What to tell the user."},
            },
            "required": ["text"],
        },
    },
}

_NAME_SESSION_SCHEMA = {
    "type": "function",
    "function": {
        "name": "name_session",
        "description": (
            "Give this session its name: the title the user finds it by in their list. "
            "Say what's being made or found out, as specifically as fits: 'Ball-pit "
            "platformer in Godot', not 'Game project' or the user's request repeated. "
            "Call it in your first turn, next to your other calls. Again only if the "
            "user's follow-ups turn the session into something else. A name the user "
            "gave it stays."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "3 to 6 words, no quotes, in the user's language.",
                },
            },
            "required": ["name"],
        },
    },
}

_STAND_BY_SCHEMA = {
    "type": "function",
    "function": {
        "name": "stand_by",
        "description": (
            "End this turn without a new final report, and wait for the user's next "
            "message. Use it after you've answered a follow-up that was conversation, not "
            "new work (a question about the work, a status check): `complete` would replace "
            "the report the user already has. Only when no subordinate is still working, "
            "and after the answers you asked for: if you messaged someone to find out, "
            "`wait_for_messages` for their answer and pass it on with `reply_to_user` "
            "first -- ending the turn stops them mid-answer."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "note": {
                    "type": "string",
                    "description": "Optional one-line note for the session history.",
                },
            },
            "required": [],
        },
    },
}


_DIRECTORY_SCHEMA = {
    "type": "function",
    "function": {
        "name": "directory",
        "description": (
            "Who's who: every lead (manager) in the company -- name, id, what they own "
            "(the first line of their charter), whom they report to, their status. "
            "Instant and free. Use it to find the lead who owns something, then "
            "`message` them directly. (The CEO is reached through your own chain.)"
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Only leads whose name or charter contains this (e.g. 'audio'). Default: all.",
                },
            },
            "required": [],
        },
    },
}


def register_management_tools() -> None:
    for schema in [
        _HIRE_SCHEMA,
        _DELIVERABLES_SCHEMA,
        _ASSIGN_SCHEMA,
        _AWAIT_RESULTS_SCHEMA,
        _REVIEW_SCHEMA,
        _REHIRE_SCHEMA,
        _FIRE_SCHEMA,
        _CHECK_STATUS_SCHEMA,
        _DIRECTORY_SCHEMA,
    ]:
        REGISTRY.register(schema, kind="management", version="1.0")
    REGISTRY.register(_COMPLETE_SCHEMA, kind="both", version="1.0")
    REGISTRY.register(_REPORT_BLOCKER_SCHEMA, kind="both", version="1.0")
    REGISTRY.register(_SUGGEST_FOLLOW_UP_SCHEMA, kind="both", version="1.0")
    REGISTRY.register(_MESSAGE_SCHEMA, kind="both", version="1.0")
    REGISTRY.register(_WAIT_FOR_MESSAGES_SCHEMA, kind="both", version="1.0")
    REGISTRY.register(_ASK_USER_SCHEMA, kind="ceo", version="1.0")
    REGISTRY.register(_REPLY_TO_USER_SCHEMA, kind="ceo", version="1.0")
    REGISTRY.register(_STAND_BY_SCHEMA, kind="ceo", version="1.0")
    REGISTRY.register(_NAME_SESSION_SCHEMA, kind="ceo", version="1.0")


register_management_tools()
