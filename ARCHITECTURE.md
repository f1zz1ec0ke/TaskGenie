# TaskGenie Architecture

## High-level overview

TaskGenie is a hierarchical multi-agent system that decomposes tasks through delegation. There is one `Agent` class; the hierarchy emerges from the `role_type` field and the prompts/tools each agent receives:

```
CEO (role_type="ceo")           -- delegates only, never does work
  Manager (role_type="manager") -- decomposes, hires workers, reviews
    Worker (role_type="worker") -- calls tools to produce output
```

The CEO is created at startup with a fixed system prompt (`CEO_ROLE_PROMPT` in `prompts.py`). Managers and workers are created at runtime when a parent calls the `hire` tool, which writes a custom role prompt that becomes the child's system prompt. The prompt templates (`MANAGER_ROLE_PROMPT_TEMPLATE`, `WORKER_ROLE_PROMPT_TEMPLATE`) inject the agent's name, parent name, and charter.

A session's agents live in its `org.Org` (`agent.org.agents`, by id); several sessions can run in one process, each with its own org. The parent-child tree is maintained via `Agent.children` and `Agent.parent` pointers. An agent's id is a safe slug of the name its manager gave it plus a random suffix (it names the agent's scratch dir and files); the name itself is only displayed.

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
- **Mail**: every agent has a mailbox (`inbox`) for messages from the user (`post_user_message`) and from other agents (`message`, `receive_mail`). At the next turn boundary (`_checkpoint`) the mail is appended as one user message, each piece labelled `[Message from ...]` / `[Reply from ... (id ...)]` (so the Archivist never pins it as the task). Mail also *wakes* a waiting agent: `await_results` waits for its handles **or** mail, and on mail returns at once -- finished handles with their results, the rest as `still_running` (still undelivered, so the agent awaits them again after reading its mail); `wait_for_messages` waits for mail alone. So a CEO or manager blocked on its team still answers within one turn. A *message* (not a reply) to an idle agent below the CEO starts a short reply run (`_start_reply_run`, also tracked in `side_tasks`): the agent answers and its `complete` report is mailed back as the reply. It's an *answering* run: afterwards the agent's status and task are restored and its team's running work is left alone (no drain) -- a manager paused on a blocker stays blocked with its workers still going. Replies never wake anyone, and an agent in a reply run only wakes its own team, so chains of wake-ups run down the tree and end. Firing an agent cancels its reply run; the sender still hears that it stopped.
- **One run per agent**: an agent's run -- assigned work or an answer -- is claimed the moment its task is created (`_own_run` / `_run_task`), before its first line runs. `assign`, `rehire` and incoming mail all check it, so two `assign`s (or an `assign` and a `message`) to the same agent in one turn can't start two runs of it: the second `assign` is refused, and the message goes to the run's inbox.
- **Tool calls are checked twice**: `_execute_tool` only runs tools in the agent's own tool list (a model can name any registered tool), and arguments that aren't a JSON object are replaced by `{}` in the stored call -- servers parse every stored call's arguments on each request (chat templates like Qwen's take a dict), so one broken string would fail all of an agent's later requests. The tool reply tells the model what it sent.
- **Talking to the user**: the CEO answers with `reply_to_user` (a `chat` event; the turn goes on) and reads its team with `check_status` -- the live state of a subtree (status and for how long, task, what it waits on or its place in the model queue, last tool, last words, unread mail), with no model calls. After a follow-up that was only conversation it calls `stand_by`: a `standby` result ends the turn without a new report (`Session.mark_standby` keeps the old one for resume).
- **User controls** (web UI): `pause()` holds the loop at that boundary until `resume()` (an agent waiting in `await_results` finishes waiting first; its team isn't paused). `fire_by_user` fires through the parent's `_tool_fire` and puts an explanation in the parent's inbox. The inbox is persisted.
- **Cancellation**: a cancelled agent (Ctrl+C, parent finished without awaiting it) seals any open tool calls with an `[interrupted]` reply and moves to status `interrupted`, so its history stays valid and a parent can `assign` it again. `await_results` reports a cancelled *child* as `{"status": "cancelled"}`; its wait (`asyncio.wait` on the child tasks and the mail event) raises when the awaiting agent *itself* is cancelled. `fire` marks the whole subtree `fired` and cancels every task in it.

## Event system

`events.py` defines a global `EventBus` (`BUS`) with bounded async queues.

```python
q = BUS.subscribe(maxsize=10_000)   # returns asyncio.Queue[Event]
BUS.publish(Event("spawn", agent_id, agent_name, data={...}))
```

When a queue fills up, `publish` drops the oldest event (never blocks the publisher). Publishing works from any thread: a subscriber's queue belongs to the loop it subscribed on, and an event from another thread (another session's) is handed over with `call_soon_threadsafe`, in the order that publisher sent them. Agent event kinds: `spawn`, `narrate`, `tool_call`, `tool_result`, `hire`, `assign`, `review`, `fire`, `rehire`, `complete`, `error`, `state`, `llm_call` (with token usage and the model's reasoning text), `blocked`, `question`, `follow_up_suggested`, `compaction_start`, `compaction_end`, `user_message`, `control`, `mail` (one agent's message to another: to_id / text / reply), `mail_read`, `chat` (the conversation: the CEO's `reply_to_user`, or what the user said -- a new task or an answer, published by the runner / prompt broker). Session kinds (agent id `session`): `session` (phase changes and notices), `prompt` (a request for user input opened/closed), `report` (a finished turn's report, rendered to safe HTML, and artifact paths). `story` carries Story Mode narration.

**Session tagging** -- every `Event` records the `SESSION_ID` context variable at creation. A session's task sets it, and asyncio copies the context into every task created from there, so each agent's events carry their session's id automatically -- including stragglers that finish after the session ended. Consumers keep only events tagged with their session: the hub routes by `event.session_id`, the session log and the narrator compare it, and an untagged event reaches none of them. (`events.belongs_to`, which also lets untagged events through, is only for a `ViewModel` fed directly, as tests do.)

Subscribers: the web hub (projects events into the `ViewModel` the browser renders), the `JSONLEventLogger` (appends to `events.jsonl` for stats and replay), the terminal `EventPrinter`, and the `StoryNarrator`.

Streaming tokens do **not** go on the bus (see *Live generation* below).

## Context management

Two mechanisms keep agents from blowing the context window (`context.py` + `archivist.py`):

**Token counting** -- A 3-chars-per-token heuristic (`count_tokens`) estimates message list size. `should_compact` checks whether the estimate exceeds `compact_at_pct` (default 80%) of `ctx_window_tokens` (default 128k).

**Large tool output dumping** -- `dump_large_tool_result` writes any tool response larger than `tool_output_limit_bytes()` -- `dump_tool_output_above_bytes` (default 128KB), but never more than about a quarter of the context window -- to chunk files in the agent's scratch dir, replacing the in-memory message with a pointer string. Every role has `read_file` to read them back (a manager's `await_results` with many reports, a CEO's `check_status`). `check_status` itself shows fewer levels of a big org (each collapsed team as counts) to stay under ~24k characters.

**Compaction** -- When the threshold is crossed, `compact_messages` (`archivist.py`) splits the message history into three bands:
1. **Head**: system prompt + original task (preserved verbatim). If the most recent instruction (a later assignment, USER FOLLOW-UP / ANSWER / UNBLOCK) would fall in the middle band, it is kept verbatim inside the summary message. So is every message the user and the agent's manager sent it mid-run (mail: "use Postgres after all"), up to 12k characters, newest kept -- instructions that change the plan must survive, not only if the summary happens to keep them. Later compactions carry them forward.
2. **Middle**: everything between head and recent (summarized)
3. **Recent**: last `compact_keep_recent` messages (preserved verbatim, snapped forward to avoid orphaning tool_call_ids)

**The agent writes the summary itself, in its own conversation.** The request is exactly the agent's next request -- same system prompt, same tools, same model, same history, its own lane of the model queue -- plus one `[Context compaction]` instruction at the end, which is never stored. A server that caches conversations (prefix caching, per-conversation KV caches) therefore reads only the instruction: with an 800k-token history at 16k tok/s that's the difference between ~0 s and ~50 s before the summary starts. The call is the agent's own (`Agent._compaction_chat`): it streams into the live view and is counted as an `llm_call` with `purpose: "compaction"`. If the agent calls a tool or replies empty, it's asked once more (same prefix); if it does it again, the Archivist writes the summary instead (a model that won't summarise would otherwise be asked again every turn). The summary's length and format are the model's call.

Whether a conversation cache can serve the compaction request (and the turn after mail is delivered as a user message) also depends on the server's chat template: one that renders earlier turns' reasoning only after the last user message re-renders every earlier turn when a user message is appended. Qwen 3.6+ / Qwen 4 templates keep it on every turn by default (`preserve_thinking`, default true): leave it on.

**The Archivist** steps in only when the agent's own request can't fit -- the forced compaction after a context-length error, or a compaction request that overflowed -- or when the agent won't write a summary. It gets `ARCHIVIST_SYSTEM_PROMPT` and the middle band rendered as a transcript (every message in full, retried once with each message cut to 2,000 characters if that overflows too), in the `system` lane. Nothing it reads comes from a cache.

Either way the summary is spliced back as a single `[archived summary ..., written by you / the Archivist]` user message, followed by the harness's **fact sheet** -- task handles still running or finished-but-unread (with who has them), the team and their statuses, files the agent wrote (`files_touched`, recorded from successful write tools and persisted) -- and then the pinned instruction, last, so the next compaction carries it forward. The turn after a compaction reads only the new, short history. If the summary doesn't reduce the estimated token count, the agent keeps its original history and records a skipped compaction.

**Reasoning stays in the history.** Each assistant turn keeps the model's reasoning under the field the server sent it in (`reasoning_content` or `reasoning`), so chat templates that render earlier turns' thinking see it -- and the request matches what the server generated, turn after turn. `TASKGENIE_RESEND_REASONING=false` drops it for APIs that reject the field. `count_tokens` counts it.

A repeat-compaction guard (`_compaction_floor`) prevents the agent from compacting every turn when one compaction didn't bring the history below threshold. Compaction stats (count, skipped, failed, tokens saved, duration) are tracked per-agent and surfaced to the parent in `RunResult`.

## Session persistence

Each session lives at `.taskgenie/sessions/<id>/`:

- **`state.json`** -- `SessionData` (task, status, history, tool signature hashes) plus an index of the agents (name, role, status, parent, tokens -- enough to list sessions without opening every agent).
- **`agents/`** -- two files per agent (format 3): a head, `<id>-<hash>-g<N>.json` (`Agent.to_dict()` without the history), and a journal of its messages, `<id>-<hash>-g<N>.jsonl` (one message per line). A save looks only at agents whose `Agent.save_fingerprint()` moved since the last one (every emitted event bumps it, plus message count / history identity / status / finished child tasks for changes that emit nothing). For those it appends the messages added since the last save to the journal, and rewrites the head (under a new name, generation `N`) only if it changed. A history that was replaced (a compaction) or edited before its end (replies sealed in on resume) -- spotted by the list's identity and its last committed message -- starts a new journal. So a save costs what changed: with 200 agents of 3 MB each and 100 of them busy, it blocks the session's loop ~0.07 s and writes kilobytes, where rewriting each changed history took 0.7 s and 330 MB. `state.json` is the commit point: its index names each agent's head and journal and how many messages and bytes of the journal are committed. A crash mid-save leaves at most a tail on a journal, which loading ignores and the next save truncates before appending. Files no index references go a save later (a reader that read the previous `state.json` a moment ago is opening them), and `Session.load` reads `state.json` again if an agent's file vanished anyway. Inside a running session the runner saves with `save_async`: the save is prepared in the event loop once the previous one is written (one consistent moment, appending after what that one committed), then written -- in parallel, each file with its fsync -- in a thread. Saves never overlap and an older one never lands after a newer one (a lock plus the generation; a cancelled `save_async` waits for its write before re-raising). A failed save is reported, not fatal -- the next one writes everything it missed. On Windows, where a file can't be replaced while someone reads it, `state.json` replaces and reads retry briefly, and readers open with share-delete so old files can be removed under them. Older sessions -- format 1 (agents inside `state.json`) and format 2 (one whole file per agent) -- load, and convert as their agents change. `Session.load(sid, agents=False)` skips the agent files (the web endpoints use that, plus `load_agent`). While a process runs a session it holds an OS lock on `session.lock`, so a second process (a `--resume` while `--serve` runs it) is refused instead of overwriting its saves.
- **`events.jsonl`** -- Append-only event log written by `JSONLEventLogger` (only that session's events), in batches. Used for post-run stats, and replayed into a `ViewModel` to show past sessions in the web UI (with a timeline scrubber) and to restore a resumed session's history in the UI. Always read as a stream (`iter_events`), never all at once. Reasoning, tool arguments and tool results are logged to 2,000 characters per field (the view shows a few hundred; full texts are in the agents' journals), so a long run with hundreds of agents doesn't produce GBs of log. Stats are kept per session as a `StatsAccumulator` fed only the rows added since the last request.
- **`view.json`** -- a checkpoint of the web view (`replay.py`): the `ViewModel` as of some row of the log, plus that row's byte offset. Rebuilding the view (resume, replay to the end) loads it and applies only the rows after it; the web hub refreshes it when a session ends and every 4 MB of log while one runs. `replay.EventIndex` keeps the byte offset of every row (built once, extended as the log grows) so the scrubber needs neither the rows nor a full read. A checkpoint that doesn't line up with the log, or was written by another `VIEW_STATE_VERSION`, is ignored. Scrubbing to a point before the end starts from a midpoint: views every 1/32 of the log, kept in memory as scans pass them.

Snapshots happen when a CEO turn starts and ends (done, blocked, question, error), every `TASKGENIE_AUTOSAVE_SECONDS` (30) while the session runs and something changed -- during turns (at scale one turn is the whole job) and while the CEO waits on the user (its team keeps working) -- and on Ctrl+C. A turn's message is saved first as `pending_turn`: if the process dies before the CEO's saved history has it (verbatim, or inside a compaction summary), resume sends it again (`ResumePlan("replay")`, with the note of who was interrupted) instead of asking the user to "continue". Agents saved mid-turn load back as `interrupted` with their open tool calls sealed. When the top of the tree finishes (or a turn ends with `stand_by`), everything still running in its team is cancelled -- including a blocked manager's workers, which a pause leaves running. Running tasks don't survive a restart, so each agent persists its `task_targets` (handle -> child) and the payloads of finished-but-unread child results (`pending_results`). After resume, `await_results` returns a persisted result, or explains that a handle's task was lost and the child (now `interrupted`, history intact) should be re-assigned. The resumed CEO is told which direct reports were interrupted. On resume (`--resume`), `Agent.bulk_load` rehydrates the agent tree and re-emits spawn/state events tagged `replay=True` so live consumers can rebuild the tree while stats ignore replays.

User-facing deliverables live separately at `./TaskGenie/<project>/`. The CEO's report is also written there as `README.md`.

## Tool system

`tools/registry.py` defines `ToolRegistry` (singleton `REGISTRY`). Each tool has a schema, a `ToolKind`, a version string, a source tag, and an optional async dispatcher.

**Three tool buckets**:
- **Management** (`kind="management"`): `hire`, `assign`, `await_results`, `review`, `rehire`, `fire`, `check_status`. Given to CEO and managers. Dispatched directly by `Agent._execute_tool`.
- **Work** (`kind="work"`): `read_file`, `write_file`, `exec_code`, `write_workspace`, `edit_workspace`, `exec_workspace`, `copy_to_workspace`, `copy_from_workspace`, plus any MCP tools. Given to workers. Dispatched via registered callables.
- **Both** (`kind="both"`): `complete`, `report_blocker`, `suggest_follow_up`, `message`, `wait_for_messages`, `list_workspace`, `read_workspace`. Available to all roles.
- **CEO-only** (`kind="ceo"`): `ask_user`, `reply_to_user`, `stand_by`. Only the CEO talks to the human.

Tool schemas carry a `schema_hash` (SHA-256 of the normalized JSON). On session resume, `Session.diff_tools_against` compares saved hashes against the current registry to surface added/removed/changed tools.

**MCP integration** -- `MCPClient` (`mcp_client.py`) reads `mcp.json`, spawns stdio MCP servers, and registers their tools as work tools. Each MCP tool call goes through `session.call_tool` with a configurable timeout. Name collisions are resolved by prefixing with the server name.

## Sessions, prompts and the terminal

`runner.SessionManager` runs sessions for both `taskgenie "task"` (one) and `taskgenie --serve` (up to `TASKGENIE_MAX_SESSIONS` at once). Each session runs on its own thread with its own event loop (`ActiveSession.loop`), apart from the UI's loop (web server, hub, terminal, prompts): a stall in one session -- a slow tool, a big save -- holds up neither the others nor the browser. Code on another thread reaches a session's agents through `ActiveSession.call(fn)`, which runs `fn` on the session's loop in its context and returns the result; `ActiveSession.wait()` / `finished` say when it ended, `cancel()` stops it. What sessions share is thread-safe: the event bus, the model queue (state under a lock, each waiter woken on its own loop), the live-token buffers, the prompt broker (an answer resolves the prompt on the asking session's loop), one HTTP client per loop in `LLM`, and MCP calls (run on the loop that owns the MCP servers). Session start / end notices reach the manager's listeners on the manager's loop. Within a session, file tools, large-output dumps, workspace walks and exports run in worker threads; at 300 agents against the demo model the session's loop is never blocked more than ~40 ms and the UI's ~20 ms. Each session also has its own `org.Org` -- its agents by id and its scratch / workspace roots -- and `SESSION_ID` set, so sessions don't see each other's agents and every event is tagged with its session. Agents reach their org as `self.org` (a hire joins its parent's); code inside a session's task can also use `org.current_org()`. Outside any session that returns a process-wide default org (tests, CLI helpers). Sessions share one model queue (see *LLM client*). `runner.SessionRunner` drives it: run a CEO turn; on `done` write the README copy and artifacts and publish a `report` event, then ask for a follow-up; on `standby` just ask for the next one; on `question`/`blocked` ask the user; on `error`/`exhausted` offer a follow-up (interactive) or exit (headless). State is snapshotted at every one of those points, and on Ctrl+C (exit code 130).

User input goes through `interaction.PromptBroker`: at most one open `Prompt` (question / blocker / followup) per session, resolved by whichever side answers first -- a browser over the WebSocket, or a line typed in the terminal (`TerminalInput`, a single stdin-reader thread). Asking is async, so the event loop -- the web server, and subordinates still running while the CEO waits -- keeps going. Headless mode has no broker and exits where input would be needed.

The terminal (`terminal.py`) shows the banner with the web UI link, one line per significant event, the open prompt, and the end-of-turn panels (final answer, stats, deliverables, artifacts).

## Live generation

`LLM.chat(on_delta=...)` streams the reply (`stream=True`, asking for usage via `stream_options` and falling back if a server rejects it) and reports each piece: content, reasoning, tool-call names and argument fragments (reassembled by index), plus a `reset` before each (re)try. `Agent._call_llm` routes those into `live.LIVE`, which keeps each agent's in-progress reply so a viewer opening an agent mid-generation sees everything so far. The web hub forwards pieces only to browsers watching that agent. Nothing here is persisted: the finished message lands in the history and the normal events.

## Web UI

`web/server.py` (aiohttp, on the UI's event loop; file reads go to threads) serves the frontend, a REST API and a WebSocket. `web/hub.py` owns one `viewmodel.ViewModel` per session -- the server-side projection of that session (agent tree and status, activity logs, counters, event log, the conversation (`chat`: what the user said, the CEO's replies, questions, blockers, reports and exchanges with its managers), file attribution from write-tool calls and results, session phase, open prompt, report, story) -- and pushes batched patches to every browser ~10 times a second; a browser that falls behind, or a bus overflow, gets a full snapshot instead. Each browser connection watches one session (by default the newest; `watch_session` switches), and every browser hears when any running session's phase changes or it starts waiting for you. A resumed session's view is rebuilt from its log in a thread (from the checkpoint), while its new events are held and applied after. The model queue (`scheduler`) goes to every browser too. Browser commands: `chat_send` (what you type in the chat, routed by the session's state: the answer to an open prompt, else a message to a running CEO, else -- with no session -- a new one), answer / abandon a prompt, follow-up commands, message / pause / resume / fire an agent (optionally its whole team), start / resume / stop sessions (`--serve` only).

The frontend (`web/static`) has no build step: Preact + htm and Cytoscape.js (vendored, with licenses), ES modules. The org chart uses a deterministic layout (teams as nested boxes, members in hire order) so it doesn't reshuffle as agents are hired. Teams wrap onto rows at the width (from a short list) that best fits the canvas's shape -- wide on a desktop, tall on a phone held upright -- and in a team with several rows the lead moves to a left lane its connectors run down. Past 60 agents, teams below the second level start collapsed. Optional dashed arrows show who is blocked in `await_results` on whom. Agent-produced text is always rendered as text; reports are rendered server-side by markdown-it with raw HTML disabled.

**Security** (`web/security.py`): a per-install token (URL on first visit, then an HttpOnly SameSite=Strict cookie named after a hash of the token so servers on other ports don't clash; a same-site refresh drops the token from the address bar), a client network allowlist (private ranges by default), same-origin checks on the WebSocket, a strict CSP, and workspace files served only as attachments with a sandbox CSP so agent-written HTML can't run on the UI's origin.

## LLM client

`LLM` (`llm.py`) is a singleton `LMStudioClient` wrapping `AsyncOpenAI` (one client per event loop, built in a thread: loading the certificate store takes ~0.5 s on Windows). It talks to any OpenAI-compatible endpoint (LM Studio, Anthropic, OpenAI, etc.) configured via `TASKGENIE_BASE_URL` and `TASKGENIE_API_KEY`.

- **Conversation ids**: every request names its conversation, `session/agent`, in `TASKGENIE_CONVERSATION_FIELD` (`user` by default), for engines that keep a cache per conversation by id. Requests with a different prompt name their own (the Archivist's `agent/archivist`, the narrator's), so they never replace an agent's cache. Engines that match prompt prefixes (llama.cpp's slot selection and `--cache-ram`, vLLM) don't need it.
- **Timeouts**: `TASKGENIE_REQUEST_TIMEOUT` (600 s) to the first streamed piece and between pieces; the SDK's own retries are off (`max_retries=0`), so a request is never re-sent while it holds a model slot -- `chat` retries itself, outside the slot.

- **Concurrency -- TaskGenie's own queue** (`scheduler.SlotScheduler`): a model server queues what it can't run yet in arrival order, so 200 worker requests would put a manager's at position 201 and everyone waiting on that manager waits too. TaskGenie therefore never has more than `TASKGENIE_MAX_CONCURRENT_LLM` requests in flight (set it to the server's slots) and orders the rest itself. Each call names a lane: `ceo`, then `manager` and `system` (the Archivist, after an overflow; first come first served between them -- an agent compacting itself uses its own lane), then `worker`, then `background` (the narrator). `TASKGENIE_PRIORITY_SLOTS` slots (default a quarter) are never used by workers, so a lead never waits for a worker's reply to finish; system calls are capped at `TASKGENIE_MAX_CONCURRENT_SYSTEM_LLM` so a burst of compactions can't take the reserved slots; background work runs only when nobody else is waiting. A retry keeps its place in line, and a cancelled waiter (or a grant cancelled before it ran) frees its place. The queue is shared by all sessions, reported to the web UI (slots in use, who's queued and where), and every `llm_call` event records `queued_ms` (Stats shows time generating vs. waiting).
- **Message shape**: adjacent plain-text `user` messages are merged at the API boundary (`coalesce_user_turns`) for chat templates that require strict user/assistant alternation. Stored history is unchanged.
- **Streaming**: with `on_delta`, replies stream (see *Live generation*); the return value is the same either way (`content`, `reasoning`, `tool_calls`, `finish_reason`, `usage`, `duration_ms`, `queued_ms`).
- **Retry**: Up to 3 retries with exponential backoff + jitter for transient errors (`APITimeoutError`, `APIConnectionError`, `InternalServerError`, `RateLimitError`, and a connection dropping mid-stream).
- **Multi-model**: Per-role model overrides via `TASKGENIE_CEO_MODEL`, `TASKGENIE_MANAGER_MODEL`, `TASKGENIE_WORKER_MODEL`. The agent passes `model_override` to `LLM.chat`; falls back to auto-detection (first model at the endpoint) if nothing is configured.

## Workspace

The shared workspace (`./TaskGenie/<project>/`) is the directory of deliverable files the user keeps after a run. All agents can read it; workers can write to it.

**Concurrent edits via `edit_workspace`**: Instead of whole-file overwrite, `edit_workspace` takes `(path, old_text, new_text)` and replaces exactly one occurrence atomically (via `mkstemp` + `os.replace`). Writes to one file (`edit_workspace`, `write_workspace`, `copy_to_workspace`) run one at a time (striped locks by path), so two workers editing different parts of a file both land; if `old_text` is no longer there (another worker changed that part), or appears multiple times (ambiguous), the tool returns an error and the agent must re-read and retry. Conflicts are explicit errors, never silent data loss.

**Lost-update detection**: `Agent.read_workspace_paths` tracks which workspace files an agent has read. If the same agent later calls `write_workspace(mode='overwrite')` on a file it previously read, the tool appends a warning nudging toward `edit_workspace`. This set persists across Archivist compaction.

**File safety**: All file I/O goes through `_safe_path` (path-escape prevention) and `_safe_open` (leaf symlink rejection via `O_NOFOLLOW`, hardlink detection via `fstat` + `st_nlink`, parent-component TOCTOU re-check via `/proc/self/fd`). Workspace listings, the zip export and the terminal's file list walk with `walk_files` / `is_link`, which never descend into a linked directory (Windows junctions included: `os.walk(followlinks=False)` follows those). `exec_*` runs with a scrubbed environment (plus the system variables Windows programs need) and, on Windows, inside a job object so a timeout or cancel ends every process the snippet started. This is best-effort hardening, not a security sandbox.

**Two exec tools**: `exec_code` (CWD = agent's private scratch) for intermediate computation, and `exec_workspace` (CWD = shared workspace) for running/testing deliverables. Both use a scrubbed environment (Python in UTF-8, `PYTHONUTF8=1`) and configurable timeout with process-group kill on expiry. Output is read as it arrives and only the first and last 128 KB of each stream are kept; past 64 MB the snippet is stopped, so a print loop can't fill the process's memory.

**`list_workspace`** walks in a thread, names dependency / VCS / cache directories (`node_modules`, `.git`, `.venv`, ...) without walking them, and shows at most 200 files per directory and 2,000 in all, counting the rest.
