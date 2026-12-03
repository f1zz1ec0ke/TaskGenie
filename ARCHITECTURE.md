# TaskGenie Architecture

## High-level overview

TaskGenie is a hierarchical multi-agent system that decomposes tasks through delegation. There is one `Agent` class; the hierarchy emerges from the `role_type` field and the prompts/tools each agent receives:

```
CEO (role_type="ceo")           -- delegates only, never does work
  Manager (role_type="manager") -- decomposes, hires workers, reviews
    Worker (role_type="worker") -- calls tools to produce output
```

The CEO is created at startup with a fixed system prompt (`CEO_ROLE_PROMPT` in `prompts.py`). Managers and workers are created at runtime when a parent calls the `hire` tool, which writes a custom role prompt that becomes the child's system prompt. The prompt templates (`MANAGER_ROLE_PROMPT_TEMPLATE`, `WORKER_ROLE_PROMPT_TEMPLATE`) inject the agent's name, parent name, and charter.

All agents live in `Agent.REGISTRY`, a class-level `dict[str, Agent]`. The parent-child tree is maintained via `Agent.children` and `Agent.parent` pointers.

## Agent loop

The core loop lives in `Agent._run_loop` (`agent.py`). Simplified:

```
for turn in range(max_turns_per_agent):
    checkpoint()                       # hold while paused; deliver user messages
    maybe_compact()                    # pre-call context trimming
    response = LLM.chat(messages, tools, on_delta=live)   # streamed
    messages.append(assistant_message)

    if no tool_calls:
        nudge the model; after 2 empty turns, auto-complete

    for each tool_call:
        if complete     -> return RunResult(kind="done")
        if report_blocker -> return RunResult(kind="blocked")
        if ask_user     -> return RunResult(kind="question")
        else            -> dispatch tool, append result message

return RunResult(kind="exhausted")
```

Key details:
- **Parallel delegation**: `assign` wraps `child.run()` in an `asyncio.Task` and returns a handle immediately. `await_results` gathers multiple handles. This lets a manager fan out work concurrently.
- **Context-length recovery**: If the LLM returns a context-window error, the loop force-compacts and retries once.
- **Seal-on-exit**: When `complete`/`report_blocker`/`ask_user` fires mid-batch, `_seal_tool_batch` appends stub tool replies for any remaining tool calls in that batch so the message history stays valid for the API.
- **Drain on terminal exit**: `_drain_pending_assignments` cancels in-flight child tasks when an agent reaches a terminal state (done/error/exhausted), bounded by a 2-second timeout.
- **User controls** (web UI): `post_user_message` queues text in the agent's `inbox`; at the next turn boundary (`_checkpoint`) it is appended as a `[Message from the user ...]` user message. `pause()` holds the loop at that boundary until `resume()` (an agent waiting in `await_results` finishes waiting first; its team isn't paused). `fire_by_user` fires through the parent's `_tool_fire` and puts an explanation in the parent's inbox. The inbox is persisted.
- **Cancellation**: a cancelled agent (Ctrl+C, parent finished without awaiting it) seals any open tool calls with an `[interrupted]` reply and moves to status `interrupted`, so its history stays valid and a parent can `assign` it again. `await_results` reports a cancelled *child* as `{"status": "cancelled"}` but re-raises when the awaiting agent *itself* is being cancelled (`Task.cancelling()`). `fire` marks the whole subtree `fired` and cancels every task in it.

## Event system

`events.py` defines a global `EventBus` (`BUS`) with bounded async queues.

```python
q = BUS.subscribe(maxsize=10_000)   # returns asyncio.Queue[Event]
BUS.publish(Event("spawn", agent_id, agent_name, data={...}))
```

When a queue fills up, `publish` drops the oldest event (never blocks the publisher). Agent event kinds: `spawn`, `narrate`, `tool_call`, `tool_result`, `hire`, `assign`, `review`, `fire`, `rehire`, `complete`, `error`, `state`, `llm_call` (with token usage and the model's reasoning text), `blocked`, `question`, `follow_up_suggested`, `compaction_start`, `compaction_end`, `user_message`, `control`. Session kinds (agent id `session`): `session` (phase changes and notices), `prompt` (a request for user input opened/closed), `report` (a finished turn's report, rendered to safe HTML, and artifact paths). `story` carries Story Mode narration.

**Session tagging** -- every `Event` records the `SESSION_ID` context variable at creation. A session's task sets it, and asyncio copies the context into every task created from there, so each agent's events carry their session's id automatically -- including stragglers that finish after the session ended. Consumers keep only their session's events (`events.belongs_to`).

Subscribers: the web hub (projects events into the `ViewModel` the browser renders), the `JSONLEventLogger` (appends to `events.jsonl` for stats and replay), the terminal `EventPrinter`, and the `StoryNarrator`.

Streaming tokens do **not** go on the bus (see *Live generation* below).

## Context management

Two mechanisms keep agents from blowing the context window (`context.py` + `archivist.py`):

**Token counting** -- A 3-chars-per-token heuristic (`count_tokens`) estimates message list size. `should_compact` checks whether the estimate exceeds `compact_at_pct` (default 80%) of `ctx_window_tokens` (default 128k).

**Large tool output dumping** -- `dump_large_tool_result` writes any tool response larger than `dump_tool_output_above_bytes` (default 128KB) to chunk files in the agent's scratch dir, replacing the in-memory message with a pointer string. The agent can retrieve the full text later via `read_file`.

**Archivist compaction** -- When the threshold is crossed, `compact_messages` (`archivist.py`) splits the message history into three bands:
1. **Head**: system prompt + original task (preserved verbatim). If the most recent instruction (a later assignment, USER FOLLOW-UP / ANSWER / UNBLOCK) would fall in the middle band, it is kept verbatim inside the summary message.
2. **Middle**: everything between head and recent (summarized)
3. **Recent**: last `compact_keep_recent` messages (preserved verbatim, snapped forward to avoid orphaning tool_call_ids)

The middle band is rendered into a transcript (every message in full; if that request overflows the archivist's context window, it is retried once with each message cut to its first 2,000 characters) and sent to the LLM with `ARCHIVIST_SYSTEM_PROMPT`, which leaves the summary's length and format to the model (it is told the band's approximate token count and the agent's context window). The result is spliced back as a single `[archived summary]` user message. If the summary doesn't reduce the estimated token count, the agent keeps its original history and records a skipped compaction.

A repeat-compaction guard (`_compaction_floor`) prevents the agent from re-invoking the archivist every turn when one compaction didn't bring the history below threshold. Compaction stats (count, skipped, failed, tokens saved, duration) are tracked per-agent and surfaced to the parent in `RunResult`.

## Session persistence

Each session lives at `.taskgenie/sessions/<id>/` with two files:

- **`state.json`** -- Full snapshot: `SessionData` (task, status, history) + serialized agent tree (`Agent.to_dict()` for every agent in `REGISTRY`) + tool signature hashes. Written atomically via `tempfile` + `os.replace` + `fsync`.
- **`events.jsonl`** -- Append-only event log written by `JSONLEventLogger` (only that session's events). Used for post-run stats, and replayed into a `ViewModel` to show past sessions in the web UI (with a timeline scrubber) and to restore a resumed session's history in the UI.

Snapshots happen at quiescent points: after the CEO's `run()` returns (done, blocked, question, error), and on Ctrl+C. Running tasks don't survive a restart, so each agent persists its `task_targets` (handle -> child) and the payloads of finished-but-unread child results (`pending_results`). After resume, `await_results` returns a persisted result, or explains that a handle's task was lost and the child (now `interrupted`, history intact) should be re-assigned. The resumed CEO is told which direct reports were interrupted. On resume (`--resume`), `Agent.bulk_load` rehydrates the agent tree and re-emits spawn/state events tagged `replay=True` so live consumers can rebuild the tree while stats ignore replays.

User-facing deliverables live separately at `./TaskGenie/<project>/`. The CEO's report is also written there as `README.md`.

## Tool system

`tools/registry.py` defines `ToolRegistry` (singleton `REGISTRY`). Each tool has a schema, a `ToolKind`, a version string, a source tag, and an optional async dispatcher.

**Three tool buckets**:
- **Management** (`kind="management"`): `hire`, `assign`, `await_results`, `review`, `rehire`, `fire`. Given to CEO and managers. Dispatched directly by `Agent._execute_tool`.
- **Work** (`kind="work"`): `read_file`, `write_file`, `exec_code`, `write_workspace`, `edit_workspace`, `exec_workspace`, `copy_to_workspace`, `copy_from_workspace`, plus any MCP tools. Given to workers. Dispatched via registered callables.
- **Both** (`kind="both"`): `complete`, `report_blocker`, `suggest_follow_up`, `list_workspace`, `read_workspace`. Available to all roles.
- **CEO-only** (`kind="ceo"`): `ask_user`. Only the CEO can pause the run to prompt the human.

Tool schemas carry a `schema_hash` (SHA-256 of the normalized JSON). On session resume, `Session.diff_tools_against` compares saved hashes against the current registry to surface added/removed/changed tools.

**MCP integration** -- `MCPClient` (`mcp_client.py`) reads `mcp.json`, spawns stdio MCP servers, and registers their tools as work tools. Each MCP tool call goes through `session.call_tool` with a configurable timeout. Name collisions are resolved by prefixing with the server name.

## Sessions, prompts and the terminal

`runner.SessionManager` runs one session at a time (agent state is process-global) for both `taskgenie "task"` and `taskgenie --serve`. Each session runs in its own task with `SESSION_ID` set. `runner.SessionRunner` drives it: run a CEO turn; on `done` write the README copy and artifacts and publish a `report` event, then ask for a follow-up; on `question`/`blocked` ask the user; on `error`/`exhausted` offer a follow-up (interactive) or exit (headless). State is snapshotted at every one of those points, and on Ctrl+C (exit code 130).

User input goes through `interaction.PromptBroker`: one open `Prompt` (question / blocker / followup) at a time, resolved by whichever side answers first -- a browser over the WebSocket, or a line typed in the terminal (`TerminalInput`, a single stdin-reader thread). Asking is async, so the event loop -- the web server, and subordinates still running while the CEO waits -- keeps going. Headless mode has no broker and exits where input would be needed.

The terminal (`terminal.py`) shows the banner with the web UI link, one line per significant event, the open prompt, and the end-of-turn panels (final answer, stats, deliverables, artifacts).

## Live generation

`LLM.chat(on_delta=...)` streams the reply (`stream=True`, asking for usage via `stream_options` and falling back if a server rejects it) and reports each piece: content, reasoning, tool-call names and argument fragments (reassembled by index), plus a `reset` before each (re)try. `Agent._call_llm` routes those into `live.LIVE`, which keeps each agent's in-progress reply so a viewer opening an agent mid-generation sees everything so far. The web hub forwards pieces only to browsers watching that agent. Nothing here is persisted: the finished message lands in the history and the normal events.

## Web UI

`web/server.py` (aiohttp, in the same event loop as the agents) serves the frontend, a REST API and a WebSocket. `web/hub.py` owns a `viewmodel.ViewModel` -- the server-side projection of the session (agent tree and status, activity logs, counters, event log, file attribution from write-tool calls and results, session phase, open prompt, report, story) -- and pushes batched patches to every browser ~10 times a second; a browser that falls behind, or a bus overflow, gets a full snapshot instead. Browser commands: answer / abandon a prompt, follow-up commands, message / pause / resume / fire an agent (optionally its whole team), start / resume / stop sessions (`--serve` only).

The frontend (`web/static`) has no build step: Preact + htm and Cytoscape.js (vendored, with licenses), ES modules. The org chart uses a deterministic layout (teams as nested boxes, members in hire order) so it doesn't reshuffle as agents are hired. Agent-produced text is always rendered as text; reports are rendered server-side by markdown-it with raw HTML disabled.

**Security** (`web/security.py`): a per-install token (URL on first visit, then an HttpOnly SameSite=Strict cookie named after a hash of the token so servers on other ports don't clash; a same-site refresh drops the token from the address bar), a client network allowlist (private ranges by default), same-origin checks on the WebSocket, a strict CSP, and workspace files served only as attachments with a sandbox CSP so agent-written HTML can't run on the UI's origin.

## LLM client

`LLM` (`llm.py`) is a singleton `LMStudioClient` wrapping `AsyncOpenAI`. It talks to any OpenAI-compatible endpoint (LM Studio, Anthropic, OpenAI, etc.) configured via `TASKGENIE_BASE_URL` and `TASKGENIE_API_KEY`.

- **Concurrency**: Two lanes. An agent semaphore (`TASKGENIE_MAX_CONCURRENT_LLM`, default 2) throttles agent LLM calls so fan-out from a manager hiring N workers doesn't overwhelm the model server. The Archivist and StoryNarrator pass `bypass_semaphore=True`, which routes them through a separate system semaphore (`TASKGENIE_MAX_CONCURRENT_SYSTEM_LLM`, default 1): compaction never queues behind agent work, and many agents compacting at once stay bounded.
- **Message shape**: adjacent plain-text `user` messages are merged at the API boundary (`coalesce_user_turns`) for chat templates that require strict user/assistant alternation. Stored history is unchanged.
- **Streaming**: with `on_delta`, replies stream (see *Live generation*); the return value is the same either way (`content`, `reasoning`, `tool_calls`, `finish_reason`, `usage`, `duration_ms`).
- **Retry**: Up to 3 retries with exponential backoff + jitter for transient errors (`APITimeoutError`, `APIConnectionError`, `InternalServerError`, `RateLimitError`, and a connection dropping mid-stream).
- **Multi-model**: Per-role model overrides via `TASKGENIE_CEO_MODEL`, `TASKGENIE_MANAGER_MODEL`, `TASKGENIE_WORKER_MODEL`. The agent passes `model_override` to `LLM.chat`; falls back to auto-detection (first model at the endpoint) if nothing is configured.

## Workspace

The shared workspace (`./TaskGenie/<project>/`) is the directory of deliverable files the user keeps after a run. All agents can read it; workers can write to it.

**Optimistic concurrency via `edit_workspace`**: Instead of whole-file overwrite, `edit_workspace` takes `(path, old_text, new_text)` and replaces exactly one occurrence atomically (via `mkstemp` + `os.replace`). If `old_text` is not found (another worker changed the file), or appears multiple times (ambiguous), the tool returns an error and the agent must re-read and retry. This surfaces concurrent-edit conflicts as explicit errors rather than silent data loss.

**Lost-update detection**: `Agent.read_workspace_paths` tracks which workspace files an agent has read. If the same agent later calls `write_workspace(mode='overwrite')` on a file it previously read, the tool appends a warning nudging toward `edit_workspace`. This set persists across Archivist compaction.

**File safety**: All file I/O goes through `_safe_path` (path-escape prevention) and `_safe_open` (leaf symlink rejection via `O_NOFOLLOW`, hardlink detection via `fstat` + `st_nlink`, parent-component TOCTOU re-check via `/proc/self/fd`). This is best-effort hardening, not a security sandbox.

**Two exec tools**: `exec_code` (CWD = agent's private scratch) for intermediate computation, and `exec_workspace` (CWD = shared workspace) for running/testing deliverables. Both use a scrubbed environment and configurable timeout with process-group kill on expiry.
